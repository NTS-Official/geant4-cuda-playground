import math
import unittest

from experiments.gate import summarize


def row(event, energy=0.511, position=(100, 0, 0), parent=0, particle='gamma'):
    return dict(EventID=event, ParentID=parent, ParticleName=particle,
                PreKineticEnergy=energy, **dict(zip(('PrePosition_X', 'PrePosition_Y', 'PrePosition_Z'), position)))


class GateSummaryTests(unittest.TestCase):
    def test_first_outer_exit_and_primary_only(self):
        rows = [row(0, position=(30, 0, 0)), row(0, .2), row(0, .3, (-100, 0, 0)),
                row(1, .511, (0, 100, 0)), row(2, .1, parent=1),
                row(3, .1, particle='e-'), row(4, .4, (0, 0, -100))]
        result = summarize(rows, 'inserts', 10, 42)
        self.assertEqual(result['escaped'], 3)
        self.assertEqual([result['spectrum'][i] for i in (200, 300, 400, 511)], [1, 0, 1, 1])
        self.assertIsNone(result['scattered_escaped'])
        self.assertEqual(sum(result['spectrum']), result['escaped'])
        self.assertEqual(len(result['spectrum']), 512)

    def test_511_roundoff_and_floor(self):
        result = summarize([row(0, .51100000001), row(1, .51099999999), row(2, .5109)], 'no-bone', 3, 1)
        self.assertEqual(result['spectrum'][511], 2)
        self.assertEqual(result['spectrum'][510], 1)

    def test_invalid_energy_and_too_many_events(self):
        for energy in (-.1, .512, math.nan):
            with self.subTest(energy=energy), self.assertRaises(ValueError):
                summarize([row(0, energy)], 'inserts', 1, 1)
        with self.assertRaises(ValueError):
            summarize([row(0), row(1)], 'inserts', 1, 1)

    def test_corner_and_outside_surface(self):
        result = summarize([row(0, position=(100, 100, 100)), row(1, position=(100, 101, 0))], 'inserts', 2, 1)
        self.assertEqual(result['escaped'], 1)


if __name__ == '__main__':
    unittest.main()
