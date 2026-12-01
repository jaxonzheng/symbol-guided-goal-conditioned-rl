"""
PDDL Symbolic Action Bridge

Bridges grounded symbolic actions (e.g., "(pick object0)") to MuJoCo state
checks using reusable predicate rules from rlkit.util.pddl_predicates.

Purpose:
- Validate action preconditions on current MuJoCo state
- Verify action effects after low-level execution
- Provide a planner-agnostic interface before planner integration
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from pddl_modules.pddl_predicates import check_alignment, check_holding, check_on_table
from pddl_modules.pddl_state_manager import PDDLStateManager


@dataclass(frozen=True)
class GroundLiteral:
    """A grounded predicate literal, e.g. (holding object0) or (not (handempty))."""

    predicate: str
    args: Tuple[str, ...] = ()
    negated: bool = False

    def __str__(self) -> str:
        inner = f"({self.predicate}{(' ' + ' '.join(self.args)) if self.args else ''})"
        return f"(not {inner})" if self.negated else inner


@dataclass(frozen=True)
class GroundAction:
    """A grounded symbolic action, e.g. pick(object0)."""

    name: str
    args: Tuple[str, ...] = ()

    def __str__(self) -> str:
        return f"({self.name}{(' ' + ' '.join(self.args)) if self.args else ''})"


@dataclass
class ActionSchema:
    """Template preconditions and effects for a symbolic action."""

    name: str
    parameters: Tuple[str, ...]
    preconditions: Tuple[GroundLiteral, ...]
    effects: Tuple[GroundLiteral, ...]


@dataclass
class PredicateCheck:
    """Result of evaluating one literal."""

    literal: GroundLiteral
    value: bool


@dataclass
class ActionExecutionReport:
    """Result of executing a symbolic action with state specs."""

    action: GroundAction
    initial_state_spec: "PDDLState"  # What must be true before action
    goal_state_spec: "PDDLState"     # What should be true after action
    goal_achieved: Optional[bool] = None  # Whether goal was verified in MuJoCo (if checked)


def parse_ground_action(action_text: str) -> GroundAction:
    """
    Parse planner-style action text into GroundAction.

    Accepted forms:
    - "(pick object0)"
    - "pick object0"
    - "pick"
    """
    text = action_text.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()

    parts = [part for part in text.split() if part]
    if not parts:
        raise ValueError(f"Cannot parse empty action text: {action_text!r}")

    name = parts[0].lower()
    args = tuple(parts[1:])
    return GroundAction(name=name, args=args)


class PDDLSymbolicActionBridge:
    """
    Planner-agnostic symbolic action bridge for MuJoCo execution.

    REFACTORED ARCHITECTURE:
    =======================
    
    Preconditions and effects are SYMBOLIC state specifications, not MuJoCo validators.
    
    Core flow for each grounded action:
    1) Extract INITIAL STATE SPEC from preconditions (what must be true)
    2) Extract GOAL STATE SPEC from effects (what should become true)
    3) Execute low-level control callback with (initial, goal) as targets
    4) Optionally verify goal reached in MuJoCo
    
    Benefits:
    - Pure state abstraction (no MuJoCo dependency in specs)
    - Goal is explicit for controller/executor
    - Controller uses pddl_predicates rules to check goal achievement
    - Clean separation: symbolic planning ↔ continuous control
    
    Example usage:
        bridge = PDDLSymbolicActionBridge.from_domain_file(manager, "domain.pddl")
        action = parse_ground_action("(pick object0)")
        
        report = bridge.execute_action(
            action=action,
            env=env,
            execute_callback=your_controller
        )
        
        # report.initial_state_spec: what must be true before
        # report.goal_state_spec: what should be true after
        # report.goal_achieved: was goal verified?
    """

    def __init__(
        self,
        manager: PDDLStateManager,
        action_schemas: Optional[Dict[str, ActionSchema]] = None,
        domain_file: Optional[Union[str, Path]] = None,
    ):
        self.manager = manager
        if action_schemas is not None and domain_file is not None:
            raise ValueError("Provide either action_schemas or domain_file, not both.")

        if action_schemas is not None:
            self.action_schemas = action_schemas
        elif domain_file is not None:
            self.action_schemas = self.load_action_schemas_from_domain(domain_file)
        else:
            raise ValueError(
                "No action schema source provided. Pass either `action_schemas` or `domain_file`."
            )

    @classmethod
    def from_domain_file(
        cls,
        manager: PDDLStateManager,
        domain_file: Union[str, Path],
    ):
        """Construct a bridge whose action schemas are loaded from a PDDL domain file."""
        return cls(manager=manager, domain_file=domain_file)

    @staticmethod
    def load_action_schemas_from_domain(domain_file: Union[str, Path]) -> Dict[str, ActionSchema]:
        """
        Parse STRIPS-style actions from a PDDL domain file.

        Supported action fragments:
        - :parameters (...)
        - :precondition (pred ...) or (and ...)
        - :effect (pred ...) or (and ...), including (not (...))

        Type annotations in parameters are ignored for grounding checks.
        """
        path = Path(domain_file)
        if not path.exists():
            raise FileNotFoundError(f"Domain file not found: {path}")

        text = path.read_text()
        parsed = PDDLSymbolicActionBridge._parse_pddl_sexpr(text)

        if not isinstance(parsed, list) or not parsed:
            raise ValueError(f"Failed parsing PDDL domain file: {path}")

        action_schemas: Dict[str, ActionSchema] = {}

        for node in parsed:
            if not (isinstance(node, list) and len(node) >= 2 and node[0] == ":action"):
                continue

            action_name = str(node[1]).lower()
            params_expr = None
            precond_expr = None
            effect_expr = None

            i = 2
            while i < len(node) - 1:
                key = node[i]
                value = node[i + 1]
                if key == ":parameters":
                    params_expr = value
                elif key == ":precondition":
                    precond_expr = value
                elif key == ":effect":
                    effect_expr = value
                i += 2

            parameters = tuple(PDDLSymbolicActionBridge._extract_parameter_variables(params_expr))
            preconditions = tuple(PDDLSymbolicActionBridge._extract_literals(precond_expr))
            effects = tuple(PDDLSymbolicActionBridge._extract_literals(
                effect_expr,
                skip_quantified_effects=True,
            ))

            action_schemas[action_name] = ActionSchema(
                name=action_name,
                parameters=parameters,
                preconditions=preconditions,
                effects=effects,
            )

        if not action_schemas:
            raise ValueError(f"No :action schemas found in domain file: {path}")

        return action_schemas

    @staticmethod
    def _parse_pddl_sexpr(text: str):
        tokens = PDDLSymbolicActionBridge._tokenize_pddl(text)
        stack: List[List] = []
        current: List = []

        for token in tokens:
            if token == "(":
                stack.append(current)
                new_list: List = []
                current.append(new_list)
                current = new_list
            elif token == ")":
                if not stack:
                    raise ValueError("Unbalanced parentheses in PDDL.")
                current = stack.pop()
            else:
                current.append(token.lower())

        if stack:
            raise ValueError("Unbalanced parentheses in PDDL.")

        # Top-level parser creates one wrapper list.
        return current[0] if len(current) == 1 else current

    @staticmethod
    def _tokenize_pddl(text: str) -> List[str]:
        # Remove ';' comments.
        no_comments = []
        for line in text.splitlines():
            idx = line.find(";")
            no_comments.append(line[:idx] if idx >= 0 else line)
        clean = "\n".join(no_comments)

        tokens: List[str] = []
        token_chars: List[str] = []
        for ch in clean:
            if ch in ("(", ")"):
                if token_chars:
                    tokens.append("".join(token_chars))
                    token_chars = []
                tokens.append(ch)
            elif ch.isspace():
                if token_chars:
                    tokens.append("".join(token_chars))
                    token_chars = []
            else:
                token_chars.append(ch)
        if token_chars:
            tokens.append("".join(token_chars))
        return tokens

    @staticmethod
    def _extract_parameter_variables(params_expr) -> List[str]:
        if not params_expr:
            return []
        if not isinstance(params_expr, list):
            return []

        variables: List[str] = []
        i = 0
        while i < len(params_expr):
            tok = params_expr[i]
            if tok == "-":
                i += 2
                continue
            if isinstance(tok, str) and tok.startswith("?"):
                variables.append(tok)
            i += 1
        return variables

    @staticmethod
    def _extract_literals(
        expr,
        skip_quantified_effects: bool = False,
    ) -> List[GroundLiteral]:
        if expr is None:
            return []
        if not isinstance(expr, list) or len(expr) == 0:
            return []

        if expr[0] == "and":
            literals: List[GroundLiteral] = []
            for part in expr[1:]:
                literals.extend(PDDLSymbolicActionBridge._extract_literals(
                    part,
                    skip_quantified_effects=skip_quantified_effects,
                ))
            return literals

        if expr[0] == "forall":
            if skip_quantified_effects:
                # These effects maintain planner-side exclusivity. Runtime
                # execution checks concrete physical postconditions instead.
                return []
            raise ValueError(
                "Quantified preconditions are not supported by the runtime bridge"
            )

        if expr[0] == "not":
            if len(expr) != 2 or not isinstance(expr[1], list) or len(expr[1]) == 0:
                raise ValueError(f"Invalid not-literal form: {expr}")
            positive = expr[1]
            pred = str(positive[0]).lower()
            args = tuple(str(x) for x in positive[1:])
            return [GroundLiteral(predicate=pred, args=args, negated=True)]

        pred = str(expr[0]).lower()
        args = tuple(str(x) for x in expr[1:])
        return [GroundLiteral(predicate=pred, args=args, negated=False)]

    def check_preconditions(
        self,
        action: GroundAction,
        model,
        data,
        num_objects: int = 20,
    ) -> List[PredicateCheck]:
        schema = self._get_schema(action)
        grounded_preconds = self._ground_literals(schema.preconditions, schema.parameters, action.args)
        return [
            PredicateCheck(literal=lit, value=self._evaluate_literal(lit, model, data, num_objects))
            for lit in grounded_preconds
        ]

    def extract_state_spec_from_literals(
        self,
        literals: Sequence[GroundLiteral],
    ) -> "PDDLState":
        """
        Extract a PDDLState specification from grounded literals.
        
        Converts symbolic predicates into a concrete PDDLState object:
        - (on-table obj0) → adds obj0 to on_table set
        - (not (handempty)) → sets handempty to False
        - etc.
        
        Args:
            literals: List of grounded GroundLiteral predicates
        
        Returns:
            PDDLState representing what these literals specify
        """
        from pddl_modules.pddl_state_manager import PDDLState
        
        on_table = set()
        aligned = set()
        holding = set()
        handempty = True
        
        for lit in literals:
            pred = lit.predicate.lower()
            
            if pred == "on-table":
                obj_id = self._parse_object_id(lit.args)
                if not lit.negated:
                    on_table.add(obj_id)
                else:
                    on_table.discard(obj_id)
            
            elif pred in ("aligned", "gripper-aligned"):
                obj_id = self._parse_object_id(lit.args)
                if not lit.negated:
                    aligned.add(obj_id)
                else:
                    aligned.discard(obj_id)
            
            elif pred == "holding":
                obj_id = self._parse_object_id(lit.args)
                if not lit.negated:
                    holding.add(obj_id)
                else:
                    holding.discard(obj_id)
            
            elif pred == "handempty":
                handempty = not lit.negated
        
        return PDDLState(
            on_table=on_table,
            aligned=aligned,
            holding=holding,
            handempty=handempty
        )

    def apply_effects_to_state(
        self,
        initial_state: "PDDLState",
        effects: Sequence[GroundLiteral],
    ) -> "PDDLState":
        """
        Apply grounded PDDL effects to an initial symbolic state.

        PDDL effects are partial: facts not mentioned by an effect persist.
        For example, align has effect (aligned object0), but object0 should
        remain on-table if that was true in the precondition state.
        """
        from pddl_modules.pddl_state_manager import PDDLState

        next_state = PDDLState(
            on_table=set(initial_state.on_table),
            aligned=set(initial_state.aligned),
            holding=set(initial_state.holding),
            handempty=initial_state.handempty,
        )

        for lit in effects:
            pred = lit.predicate.lower()

            if pred == "on-table":
                obj_id = self._parse_object_id(lit.args)
                if lit.negated:
                    next_state.on_table.discard(obj_id)
                else:
                    next_state.on_table.add(obj_id)

            elif pred in ("aligned", "gripper-aligned"):
                obj_id = self._parse_object_id(lit.args)
                if lit.negated:
                    next_state.aligned.discard(obj_id)
                else:
                    next_state.aligned.add(obj_id)

            elif pred == "holding":
                obj_id = self._parse_object_id(lit.args)
                if lit.negated:
                    next_state.holding.discard(obj_id)
                else:
                    next_state.holding.add(obj_id)

            elif pred == "handempty":
                next_state.handempty = not lit.negated

        return next_state

    def execute_action(
        self,
        action: GroundAction,
        env,
        execute_callback: Callable[["GroundAction", "PDDLState", "PDDLState", object], None],
        num_objects: int = 20,
        verify_goal: bool = False,
    ) -> ActionExecutionReport:
        """
        Execute a grounded symbolic action with state specs.

        REFACTORED: Extract state specs from preconditions/effects instead of checking MuJoCo.
        
        Args:
            action: Ground symbolic action (e.g., "(pick object0)")
            env: Environment exposing env.model and env.data
            execute_callback: Low-level controller callback.
                Called as: execute_callback(action, initial_state, goal_state, env)
                Responsible for low-level MuJoCo control to reach goal_state.
            num_objects: Upper bound for object IDs
            verify_goal: If True, verify goal_state in MuJoCo after execution
        
        Returns:
            ActionExecutionReport with initial/goal state specs and verification result
        
        Example:
            def my_controller(action, initial, goal, env):
                # Use initial and goal as targets for your low-level controller
                if action.name == "align":
                    while not check_alignment(...):
                        move_gripper(env)
            
            report = bridge.execute_action(
                action=pick_action,
                env=env,
                execute_callback=my_controller,
                verify_goal=True
            )
        """
        schema = self._get_schema(action)
        
        # Ground the preconditions and effects
        grounded_preconds = self._ground_literals(schema.preconditions, schema.parameters, action.args)
        grounded_effects = self._ground_literals(schema.effects, schema.parameters, action.args)
        
        # Extract initial spec, then apply partial effects with persistence.
        initial_state_spec = self.extract_state_spec_from_literals(grounded_preconds)
        goal_state_spec = self.apply_effects_to_state(initial_state_spec, grounded_effects)
        
        print(f"[Action] {action}")
        print(f"  Initial state: {initial_state_spec}")
        print(f"  Goal state: {goal_state_spec}")
        
        # Execute the low-level controller with state specs
        execute_callback(action, initial_state_spec, goal_state_spec, env)
        
        # Optionally verify goal was reached
        goal_achieved = None
        if verify_goal:
            goal_achieved = self._verify_goal_in_mujoco(goal_state_spec, env.model, env.data, num_objects)
            print(f"  Goal verified: {goal_achieved}")
        
        return ActionExecutionReport(
            action=action,
            initial_state_spec=initial_state_spec,
            goal_state_spec=goal_state_spec,
            goal_achieved=goal_achieved,
        )

    def _verify_goal_in_mujoco(self, goal_state: "PDDLState", model, data, num_objects: int) -> bool:
        """
        Verify that goal state is satisfied in current MuJoCo state.
        
        Uses predicate rules from pddl_predicates to check each goal.
        """
        # Check on_table
        for obj_id in goal_state.on_table:
            obj_pos = self._get_object_position(model, data, obj_id)
            if obj_pos is None:
                return False
            x, y, z = obj_pos
            if not check_on_table(x, y, z, self.manager.table_x_min, self.manager.table_x_max,
                                  self.manager.table_y_min, self.manager.table_y_max, self.manager.table_z_threshold):
                return False
        
        # Check aligned
        for obj_id in goal_state.aligned:
            obj_pos = self._get_object_position(model, data, obj_id)
            ee_pos = self._get_ee_position(model, data)
            if obj_pos is None or ee_pos is None:
                return False
            if not check_alignment(np.asarray(ee_pos), np.asarray(obj_pos), self.manager.align_distance_threshold):
                return False
        
        # Check holding
        for obj_id in goal_state.holding:
            if not check_holding(model, data, obj_id, self.manager.finger_geom_ids):
                return False
        
        # Check handempty
        if goal_state.handempty:
            for obj_id in range(num_objects):
                if check_holding(model, data, obj_id, self.manager.finger_geom_ids):
                    return False
        
        return True

    def check_effects(
        self,
        action: GroundAction,
        model,
        data,
        num_objects: int = 20,
    ) -> List[PredicateCheck]:
        schema = self._get_schema(action)
        grounded_effects = self._ground_literals(schema.effects, schema.parameters, action.args)
        return [
            PredicateCheck(literal=lit, value=self._evaluate_literal(lit, model, data, num_objects))
            for lit in grounded_effects
        ]

    def check_action(
        self,
        action: GroundAction,
        model,
        data,
        num_objects: int = 20,
    ) -> ActionExecutionReport:
        schema = self._get_schema(action)
        grounded_preconds = self._ground_literals(schema.preconditions, schema.parameters, action.args)
        grounded_effects = self._ground_literals(schema.effects, schema.parameters, action.args)
        
        initial_state_spec = self.extract_state_spec_from_literals(grounded_preconds)
        goal_state_spec = self.apply_effects_to_state(initial_state_spec, grounded_effects)
        
        return ActionExecutionReport(
            action=action,
            initial_state_spec=initial_state_spec,
            goal_state_spec=goal_state_spec,
        )

    def check_preconditions(
        self,
        action: GroundAction,
        model,
        data,
        num_objects: int = 20,
    ) -> List[PredicateCheck]:
        schema = self._get_schema(action)
        grounded_preconds = self._ground_literals(schema.preconditions, schema.parameters, action.args)
        return [
            PredicateCheck(literal=lit, value=self._evaluate_literal(lit, model, data, num_objects))
            for lit in grounded_preconds
        ]

    def _get_schema(self, action: GroundAction) -> ActionSchema:
        if action.name not in self.action_schemas:
            raise KeyError(
                f"Unknown action '{action.name}'. Available: {sorted(self.action_schemas.keys())}"
            )
        schema = self.action_schemas[action.name]
        if len(action.args) != len(schema.parameters):
            raise ValueError(
                f"Action '{action.name}' expects {len(schema.parameters)} args "
                f"{schema.parameters}, got {len(action.args)} args {action.args}."
            )
        return schema

    @staticmethod
    def _ground_literals(
        literals: Sequence[GroundLiteral],
        parameters: Sequence[str],
        bound_args: Sequence[str],
    ) -> List[GroundLiteral]:
        mapping = {param: arg for param, arg in zip(parameters, bound_args)}
        grounded: List[GroundLiteral] = []
        for lit in literals:
            grounded_args = tuple(mapping.get(arg, arg) for arg in lit.args)
            grounded.append(GroundLiteral(predicate=lit.predicate, args=grounded_args, negated=lit.negated))
        return grounded

    def _evaluate_literal(self, literal: GroundLiteral, model, data, num_objects: int) -> bool:
        positive_value = self._evaluate_positive_predicate(
            predicate=literal.predicate,
            args=literal.args,
            model=model,
            data=data,
            num_objects=num_objects,
        )
        return (not positive_value) if literal.negated else positive_value

    def _evaluate_positive_predicate(
        self,
        predicate: str,
        args: Tuple[str, ...],
        model,
        data,
        num_objects: int,
    ) -> bool:
        pred = predicate.lower()
        if self.manager.predicate_evaluator is not None:
            return self.manager.predicate_evaluator.evaluate_positive(pred, args)

        if pred == "on-table":
            obj_id = self._parse_object_id(args)
            obj_pos = self._get_object_position(model, data, obj_id)
            if obj_pos is None:
                return False
            x, y, z = obj_pos
            return check_on_table(
                x,
                y,
                z,
                self.manager.table_x_min,
                self.manager.table_x_max,
                self.manager.table_y_min,
                self.manager.table_y_max,
                self.manager.table_z_threshold,
            )

        if pred in ("aligned", "gripper-aligned"):
            obj_id = self._parse_object_id(args)
            obj_pos = self._get_object_position(model, data, obj_id)
            ee_pos = self._get_ee_position(model, data)
            if obj_pos is None or ee_pos is None:
                return False
            return check_alignment(
                ee_pos=np.asarray(ee_pos),
                obj_pos=np.asarray(obj_pos),
                threshold=self.manager.align_distance_threshold,
            )

        if pred == "holding":
            obj_id = self._parse_object_id(args)
            return check_holding(
                model=model,
                data=data,
                obj_id=obj_id,
                finger_geom_ids=self.manager.finger_geom_ids,
            )

        if pred == "handempty":
            return self._check_handempty(model, data, num_objects=num_objects)

        raise NotImplementedError(
            f"Predicate '{predicate}' is not implemented in PDDLSymbolicActionBridge."
        )

    @staticmethod
    def _parse_object_id(args: Tuple[str, ...]) -> int:
        object_tokens = [token for token in args if token.startswith("object")]
        if len(object_tokens) != 1:
            raise ValueError(f"Expected one object argument, got: {args}")
        token = object_tokens[0]
        if not token.startswith("object"):
            raise ValueError(f"Object token must start with 'object', got: {token}")
        suffix = token[len("object") :]
        if not suffix.isdigit():
            raise ValueError(f"Object token must end with integer id, got: {token}")
        return int(suffix)

    @staticmethod
    def _get_object_position(model, data, obj_id: int):
        import mujoco

        body_name = f"object{obj_id}"
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            return None

        try:
            x, y, z = data.body_xpos[body_id]
        except (AttributeError, TypeError):
            x, y, z = data.xpos[body_id]
        return float(x), float(y), float(z)

    def _get_ee_position(self, model, data):
        try:
            ee_site_id = model.site(self.manager.ee_site_name).id
            ee_pos = data.site_xpos[ee_site_id]
        except Exception:
            ee_pos = None

        if ee_pos is None:
            return None
        return np.asarray(ee_pos, dtype=float)

    def _check_handempty(self, model, data, num_objects: int) -> bool:
        for obj_id in range(num_objects):
            if check_holding(model, data, obj_id, self.manager.finger_geom_ids):
                return False
        return True


def format_checks(checks: Iterable[PredicateCheck]) -> List[str]:
    """Format checks for logging/debugging."""
    return [f"{str(check.literal):<28} -> {check.value}" for check in checks]
