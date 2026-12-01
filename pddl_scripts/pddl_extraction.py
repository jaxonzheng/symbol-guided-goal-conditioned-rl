#!/usr/bin/env python3
"""PDDL state extraction from live MuJoCo ground truth."""

import sys
from pathlib import Path
import json

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from pddl_modules import PDDLStateManager
from pddl_modules.pddl_state_manager import state_to_dict


def extract_pddl_from_mujoco(
    env,
    num_objects: int = 1,
    num_containers: int = 1,
    verbose: bool = True,
):
    """Extract all curriculum predicates through the authoritative evaluator."""
    print("=" * 70)
    print("Extracting live curriculum PDDL state from MuJoCo")
    print("=" * 70)

    container_ids = tuple(range(num_containers))
    manager = PDDLStateManager.from_env(
        env,
        verbose=verbose,
        container_ids=container_ids,
    )
    state = manager.extract_state_from_mujoco(
        model=env.model,
        data=env.data,
        num_objects=num_objects,
        container_ids=container_ids,
    )
    pddl_init = manager.state_to_pddl_init_string(
        state,
        vocabulary="curriculum",
    )
    pddl_dict = manager.predicates_to_pddl_format(
        state,
        vocabulary="curriculum",
    )

    print(f"\nLive state: {state}")
    print("\nPDDL init facts:")
    for line in pddl_init.split("\n    "):
        print(f"  {line}")
    return state, pddl_init, pddl_dict


def generate_pddl_problem_file(
    pddl_init: str,
    num_objects: int = 1,
    domain_name: str = "stretch_pick",
    goal_facts=None,
):
    """
    Generate PDDL problem file from extracted :init section.
    
    Args:
        pddl_init: PDDL :init facts string
        num_objects: Number of objects
        domain_name: PDDL domain name, matching the domain file.
        goal_facts: Iterable of goal fact strings, e.g. ["(aligned object0)"].
    
    Returns:
        Path to generated problem file
    """
    print(f"\n[Step 5] Generate PDDL problem file...")

    if goal_facts is None:
        goal_facts = ["(aligned object0)"]
    goal_body = "\n      ".join(goal_facts)
    
    problem_template = f"""(define (problem pick-task)
  (:domain {domain_name})
  (:objects
    {' '.join(f'object{i}' for i in range(num_objects))} - object
  )
  (:init
    {pddl_init}
  )
  (:goal
    (and
      {goal_body}
    )
  )
)
"""
    
    output_dir = repo_root / "pddl_file"
    output_dir.mkdir(exist_ok=True)
    problem_file = output_dir / "pick01_problem.pddl"
    
    with open(problem_file, 'w') as f:
        f.write(problem_template)
    
    print(f"✓ PDDL problem file generated: {problem_file}")
    print(f"\nProblem file content:")
    print("---" * 20)
    print(problem_template)
    print("---" * 20)
    
    return problem_file


def save_state_to_json(state, num_objects: int = 1):
    """
    Save extracted PDDL state to JSON file.
    
    Args:
        state: PDDLState object
        num_objects: Number of objects
    
    Returns:
        Path to saved JSON file
    """
    print(f"\n[Step 6] Save state to JSON...")
    
    state_dict = state_to_dict(state)
    
    output_dir = repo_root / "visualizations"
    output_dir.mkdir(exist_ok=True)
    
    state_file = output_dir / "pddl_state_extracted.json"
    
    with open(state_file, 'w') as f:
        json.dump(state_dict, f, indent=2)
    
    print(f"✓ State saved to {state_file}")
    print(f"  Content: {json.dumps(state_dict, indent=2)}")
    
    return state_file


def main():
    """Main entry point - extract PDDL state from MuJoCo."""
    print("\n")
    
    # Import environment
    try:
        from stretch_env.stretch_pick_env import StretchPickEnv
    except ImportError as e:
        print("ERROR: Could not import StretchPickEnv")
        print(f"  {e}")
        print("\nMake sure gymnasium and mujoco are installed:")
        print("  pip install gymnasium mujoco")
        return
    
    # Initialize environment
    print("Initializing StretchPickEnv...")
    num_objects = 1
    env = StretchPickEnv(num_objects=num_objects)
    obs_result = env.reset()
    
    # Handle both old (obs) and new (obs, info) reset return formats
    if isinstance(obs_result, tuple):
        obs, info = obs_result
    else:
        obs = obs_result
    
    print(f"✓ Environment initialized")
    if hasattr(obs, 'shape'):
        print(f"  Observation shape: {obs.shape}")
    else:
        print(f"  Observation type: {type(obs)}")
    
    # Extract PDDL state from MuJoCo
    state, pddl_init, pddl_dict = extract_pddl_from_mujoco(
        env, 
        num_objects=num_objects,
        verbose=True  # Show detailed conversion process
    )
    
    # Generate PDDL problem file
    problem_file = generate_pddl_problem_file(pddl_init, num_objects)
    
    # Save state to JSON
    state_file = save_state_to_json(state, num_objects)
    
    # Summary
    print("\n" + "=" * 70)
    print("✓ PDDL Extraction Complete!")
    print("=" * 70)
    print("\nGenerated files:")
    print(f"  - {problem_file}")
    print(f"  - {state_file}")
    print("\nExtracted state (ground truth from MuJoCo):")
    print(f"  On table: {sorted(state.on_table)}")
    print(f"  Aligned: {sorted(state.aligned)}")
    print(f"  Holding: {sorted(state.holding)}")
    print(f"  Hand empty: {state.handempty}")
    
    # Explain the conversion
    print("\n" + "=" * 70)
    print("Conversion Process Summary")
    print("=" * 70)
    print("""
Continuous State (MuJoCo) → Discrete Predicates (PDDL)
─────────────────────────────────────────────────────

1. READ COORDINATES from MuJoCo:
   - data.body_xpos[body_id] → (x, y, z) for each object
   - data.contact[] → contact forces between gripper andObjects
   
2. APPLY RULES to convert to predicates:
   
   ✓ on-table(obj):
     IF z >= z_threshold AND
        x_min <= x <= x_max AND
        y_min <= y <= y_max
     THEN obj is on_table
   
   ✓ holding(obj):
     IF left_finger contacting obj AND
        right_finger contacting obj
     THEN obj is holding
   
   ✓ handempty:
     IF holding set is empty (no objects held)
     THEN handempty is true
   
3. COLLECT PREDICATES into PDDLState:
   PDDLState(on_table={}, holding={}, handempty=bool)
   
4. FORMAT as PDDL facts:
   (on-table object0)
   (on-table object1)
   (holding object2)
   
Example:
────────
If object0 is at (0.1, -0.55, 0.75) and table bounds are:
  X: [-0.3, 0.3], Y: [-0.65, -0.45], Z_threshold: 0.73

Then: z=0.75 >= 0.73 ✓
      -0.3 <= 0.1 <= 0.3 ✓
      -0.65 <= -0.55 <= -0.45 ✓
      → object0 is ON-TABLE
    """)


if __name__ == '__main__':
    main()
