import unittest

import numpy as np

from rlkit.samplers.data_collector.path_collector import MdpPathCollector


class ExactEvaluationPathCollectionTest(unittest.TestCase):
    def test_collects_exact_number_of_variable_length_paths(self):
        lengths = iter((2, 4, 1))

        def fake_rollout(_env, _policy, max_path_length):
            length = next(lengths)
            self.assertLessEqual(length, max_path_length)
            return {
                'actions': np.zeros((length, 1)),
                'dones': np.asarray([False] * (length - 1) + [True]),
            }

        collector = MdpPathCollector(None, None, rollout_fn=fake_rollout)
        paths = collector.collect_new_paths_by_count(
            max_path_length=5,
            num_paths=3,
            discard_incomplete_paths=True,
        )

        self.assertEqual(len(paths), 3)
        self.assertEqual(collector.get_diagnostics()['num paths total'], 3)
        self.assertEqual(collector.get_diagnostics()['num steps total'], 7)

    def test_rejects_negative_path_count(self):
        collector = MdpPathCollector(None, None)
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            collector.collect_new_paths_by_count(5, -1, True)


if __name__ == '__main__':
    unittest.main()
