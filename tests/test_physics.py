import unittest
from pathlib import Path

import numpy as np

from experiments.geometry import geometry
from experiments.materials import cross_sections
from experiments.run import simulate


class PhotonPhysicsTests(unittest.TestCase):
    def test_water_at_511_keV(self):
        table = cross_sections()
        n = 50000
        engines = ['cpu']
        if Path('build/photon_gpu.exe').exists():
            engines.append('cuda')
        for backend in engines:
            for method in ('dda', 'local', 'woodcock'):
                with self.subTest(backend=backend, method=method):
                    row = simulate(table, geometry('water'), backend=backend, method=method,
                                   histories=n, seed=1234, batch=8192, profile=False)
                    expected = np.exp(-20 * sum(table[-1, 0]))
                    se = np.sqrt(expected*(1-expected)/n)
                    self.assertLess(abs(row['uncollided']/n-expected), 5*se)

    def test_single_compton_energy_distribution(self):
        # Only the top energy node interacts. Almost all first scatters then
        # free-stream; the small 510-511 interpolation interval is allowed for.
        table = np.zeros((502, 3, 2))
        table[-1, :, 0] = 0.2
        row = simulate(table, geometry('water'), backend='cpu', method='woodcock',
                       histories=100000, seed=874, batch=4096, profile=True)
        cosines = np.linspace(-1., 1., 100001)
        k = 1/(1 + 511/510.99895 * (1-cosines))
        weights = k*k*(k+1/k-1+cosines**2)
        spectrum = np.asarray(row['spectrum'][:511])
        self.assertEqual(int(spectrum[:169].sum()), 0)
        self.assertAlmostEqual(np.average(np.arange(511)+.5, weights=spectrum),
                               np.average(511*k, weights=weights), delta=2.5)
