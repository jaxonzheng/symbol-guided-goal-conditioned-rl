import unittest

from rlkit.networks.contrastive_networks import ContrastiveQf


class PretrainedReprNormTest(unittest.TestCase):
    def test_saved_critic_normalization_can_be_overridden(self):
        critic = ContrastiveQf.__new__(ContrastiveQf)
        critic._repr_norm = True

        critic.set_repr_norm(False)
        self.assertFalse(critic.repr_norm)

        critic.set_repr_norm(True)
        self.assertTrue(critic.repr_norm)


if __name__ == "__main__":
    unittest.main()
