from pathlib import Path
import unittest

from pddl_modules.pddl_descriptor_bridge import PDDLSymbolicActionBridge


REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_FILES = (
    REPO_ROOT / "pddl_file" / "curriculum_domain.pddl",
    REPO_ROOT / "pddl_file" / "curriculum_training_domain.pddl",
)


class ExclusivePDDLEffectsTest(unittest.TestCase):
    def test_domains_declare_exclusive_symbolic_effects(self):
        for domain_file in DOMAIN_FILES:
            text = domain_file.read_text()
            self.assertIn("(forall (?other - object)", text)
            self.assertIn("(forall (?other-container - container)", text)

    def test_runtime_parser_keeps_only_concrete_physical_effects(self):
        for domain_file in DOMAIN_FILES:
            schemas = PDDLSymbolicActionBridge.load_action_schemas_from_domain(
                domain_file
            )
            align_effects = schemas["align"].effects

            self.assertIn(
                "(gripper-aligned ?o)",
                [str(effect) for effect in align_effects],
            )
            self.assertTrue(
                all(
                    effect.predicate != "forall"
                    for schema in schemas.values()
                    for effect in schema.effects
                )
            )


if __name__ == "__main__":
    unittest.main()
