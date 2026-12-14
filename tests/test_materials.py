import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from experiments.materials import MATERIALS, cross_sections


class MaterialsTests(unittest.TestCase):
    def test_gate_materials_use_geant4_recipes_and_experiment_densities(self):
        self.assertIsInstance(MATERIALS, list)
        self.assertEqual(len(MATERIALS), 3)
        self.assertEqual([m['density'] for m in MATERIALS], [1.0, 0.26, 1.92])
        names = [material['name'] for material in MATERIALS]
        self.assertEqual(len(set(names)), 3)
        self.assertTrue(all(isinstance(name, str) and name and name.isascii() for name in names))
        for material in MATERIALS:
            with self.subTest(material=material['name']):
                self.assertEqual(set(material), {'name', 'density', 'fractions'})
                self.assertIsInstance(material['density'], float)
                self.assertIsInstance(material['fractions'], dict)
                self.assertTrue(all(isinstance(f, float) and f > 0 for f in material['fractions'].values()))
                self.assertAlmostEqual(sum(material['fractions'].values()), 1.0, places=14)
        self.assertEqual(set(MATERIALS[0]['fractions']), {'H', 'O'})
        self.assertAlmostEqual(MATERIALS[0]['fractions']['H'], 0.111898477841067, places=14)
        self.assertEqual(MATERIALS[1]['fractions'], {
            'H': 0.105, 'C': 0.083, 'N': 0.023, 'O': 0.779, 'Na': 0.002,
            'P': 0.001, 'S': 0.002, 'Cl': 0.003, 'K': 0.002,
        })
        self.assertEqual(MATERIALS[2]['fractions'], {
            'H': 0.034, 'C': 0.155, 'N': 0.042, 'O': 0.435, 'Na': 0.001,
            'Mg': 0.002, 'P': 0.103, 'S': 0.003, 'Ca': 0.225,
        })

    def test_entire_grid_is_positive_finite_float64_and_c_contiguous(self):
        table = cross_sections()
        self.assertIsInstance(table, np.ndarray)
        self.assertEqual(table.shape, (502, 3, 2))
        self.assertEqual(table.dtype, np.dtype(np.float64))
        self.assertTrue(table.flags.c_contiguous)
        self.assertTrue(np.isfinite(table).all())
        self.assertTrue((table > 0).all())

    def test_geant4_source_reference_points_in_inverse_cm(self):
        # Scalar evaluation of the source formulas, using the full, untrimmed
        # Sandia rows and summing via atom number densities (see docs/materials.md).
        expected = {
            10: [[0.1470558931563, 4.854142892077],
                 [0.03802083685827, 1.297701670357],
                 [0.2492501676582, 52.81195538391]],
            170: [[0.141129457636, 0.000475067419477],
                  [0.03645765356276, 0.0001338555153966],
                  [0.2499629974971, 0.009219508518513]],
            511: [[0.09616940833001, 0.00001746095311731],
                  [0.02484246229492, 0.000005002350151317],
                  [0.1711085727613, 0.0003688207863456]],
        }
        table = cross_sections()
        for energy_keV, parts_per_cm in expected.items():
            with self.subTest(energy_keV=energy_keV):
                np.testing.assert_allclose(table[energy_keV - 10], parts_per_cm, rtol=2e-10, atol=0)

    def test_sandia_breakpoints_use_the_new_row_at_its_left_edge(self):
        table = cross_sections()
        energy_keV = np.array([19, 20, 99, 100, 499, 500])
        expected_bone_pe_per_cm = [
            8.114224105915, 6.964347916836, 0.04821337789734,
            0.04808669852841, 0.0003901282678169, 0.0003926146973279,
        ]
        np.testing.assert_allclose(table[energy_keV - 10, 2, 1], expected_bone_pe_per_cm, rtol=2e-10, atol=0)

    def test_returns_an_independent_table(self):
        first = cross_sections()
        second = cross_sections()
        self.assertFalse(np.shares_memory(first, second))
        np.testing.assert_array_equal(first, second)

    def test_can_run_with_a_different_working_directory(self):
        root = Path(__file__).resolve().parents[1]
        subprocess.run(
            [sys.executable, '-B', '-c',
             'import sys; sys.path.insert(0, sys.argv[1]); '
             'from experiments.materials import cross_sections; '
             'assert cross_sections().shape == (502, 3, 2)', str(root)],
            cwd=Path(sys.executable).parent,
            check=True,
            capture_output=True,
            text=True,
        )


if __name__ == '__main__':
    unittest.main()
