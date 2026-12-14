import unittest
from pathlib import Path

import numpy as np

from experiments.geometry import geometry, reference
from experiments.run import simulate


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.table = np.zeros((502, 3, 2))
        self.table[:, :, 1] = [0.10, 0.03, 0.20]

    def fire(self, method='dda', case='layers', backend='cpu', batch=4096):
        return simulate(self.table, geometry(case), backend=backend, method=method,
                        histories=30000, seed=314159, batch=batch, profile=True)

    def test_layer_transmission_and_first_collision(self):
        for method in ('dda', 'woodcock', 'local'):
            with self.subTest(method=method):
                row = self.fire(method)
                n = row['histories']
                t = np.exp(-(.10 * 10 + .03 * 6 + .20 * 4))
                self.assertAlmostEqual(row['expected_transmission'], t)
                self.assertLess(abs(row['uncollided'] / n - t), 5 * np.sqrt(t*(1-t)/n))
                self.assertEqual(row['escaped'], row['uncollided'])
                self.assertEqual(row['spectrum'][511], row['escaped'])
                observed = np.cumsum(row['first_depth']) / n
                exact = np.cumsum(row['expected_first_depth'])
                self.assertLess(np.max(abs(observed - exact)), 0.014)

    def test_vacuum_and_diagonal_rays(self):
        self.table.fill(0)
        for method in ('dda', 'woodcock', 'local'):
            row = self.fire(method, 'inserts')
            self.assertEqual(row['uncollided'], row['histories'])

    def test_scattering_conserves_energy_and_counts(self):
        self.table[:, :, 0] = 0.12
        self.table[:, :, 1] = 0.0
        for method in ('dda', 'woodcock', 'local'):
            row = self.fire(method, 'inserts')
            self.assertGreater(row['scattered_escaped'], 0)
            self.assertAlmostEqual(row['escaped_keV'] + sum(row['deposit_keV']),
                                   row['histories'] * 511, places=4)
            self.assertEqual(sum(row['first_depth']) + row['uncollided'], row['histories'])
            self.assertEqual(sum(row['spectrum']), row['escaped'])

    def test_local_skips_null_collisions_in_homogeneous_blocks(self):
        row = self.fire('local')
        self.assertEqual(row['null_collisions'], 0)
        self.assertGreater(self.fire('woodcock')['null_collisions'], 0)

    def test_invalid_table_is_rejected(self):
        self.table[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.fire()

    def test_cuda_queue_and_batch_do_not_change_histories(self):
        if not Path('build/photon_gpu.exe').exists():
            self.skipTest('CUDA target not built')
        self.table[:, :, 0] = 0.12
        a = self.fire('woodcock', 'inserts', 'cuda')
        b = self.fire('wavefront', 'inserts', 'cuda', 7001)
        for field in ('spectrum', 'first_depth', 'deposit_keV', 'collisions', 'null_collisions'):
            self.assertEqual(a[field], b[field], field)

    def test_analytic_unscattered_depth_normalizes(self):
        for case in ('water', 'layers'):
            t, depth = reference(geometry(case), self.table)
            self.assertAlmostEqual(sum(depth) + t, 1)
