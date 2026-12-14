import unittest

from experiments import report


class ComparisonTests(unittest.TestCase):
    def test_identical_seed_pairs_cancel_sampling_noise(self):
        rows = []
        for backend in ('cpu', 'cuda'):
            for seed in ([1, 2] if backend == 'cpu' else [2, 1]):
                rows.append(dict(case='water', backend=backend, method='dda', histories=100,
                                 profile=False, seed=seed, escaped=80+seed, scattered_escaped=10,
                                 uncollided=70+seed, first_depth=[0]*200, expected_transmission=None,
                                 expected_first_depth=None, transport_s=1 if backend=='cpu' else 0.5,
                                 total_s=2))
        groups = report.summarize(rows)
        key = ('water', 'cuda', 'dda', 100, False)
        mean, se = report.difference(groups, key, 'transmission')
        self.assertEqual(mean, 0.)
        self.assertEqual(se, 0.)
        self.assertEqual(groups[key]['speedup_vs_cpu_dda'][0], 2.)
