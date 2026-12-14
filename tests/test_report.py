import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from experiments import report


def run(seed=1, profile=False, backend='cpu', case='inserts', histories=100):
    spectrum = [0] * 512
    spectrum[511] = 40
    value = dict(case=case, backend=backend, method='geant4' if backend == 'gate' else 'dda', histories=histories, seed=seed, escaped=40, scattered_escaped=10, spectrum=spectrum)
    if backend == 'gate':
        value['profile'] = None
    if backend != 'gate':
        value.update(uncollided=30, first_depth=[0] * 200, deposit_keV=[0] * 200, expected_transmission=0.3, expected_first_depth=[0] * 200, side_cm=20, transport_s=2.0, total_s=4.0, profile=profile, collisions=30 if profile else None, null_collisions=10 if profile else None, crossings=100 if profile else None)
    return value


class ReportTests(unittest.TestCase):
    def test_single_run_has_no_standard_error(self):
        mean, se = report.statistics([0.4])
        self.assertAlmostEqual(float(mean), 0.4)
        self.assertTrue(math.isnan(float(se)))

    def test_repeats_and_profiles_stay_separate(self):
        groups = report.summarize([run(1), run(2), run(1, True), run(2, True)])
        timed = groups[('inserts', 'cpu', 'dda', 100, False)]
        counted = groups[('inserts', 'cpu', 'dda', 100, True)]
        self.assertEqual(timed['transport_throughput'][0], 50)
        self.assertNotIn('transport_throughput', counted)
        self.assertNotIn('escape_fraction', counted)
        self.assertEqual(counted['null_collision_fraction'][0], 0.25)
        self.assertEqual(timed['escape_fraction'][2], 2)

    def test_profile_only_keeps_physics(self):
        groups = report.summarize([run(profile=True)])
        self.assertIn('spectrum_per_history', next(iter(groups.values())))

    def test_gate_reference_and_difference(self):
        cpu = run()
        gate = run(3, backend='gate')
        gate['escaped'] = 50
        gate['spectrum'][511] = 50
        groups = report.summarize([cpu, gate])
        key = ('inserts', 'cpu', 'dda', 100, False)
        self.assertEqual(report.reference(groups, key, 'escape_fraction')[1], 'gate')
        with tempfile.TemporaryDirectory() as folder:
            report.write_csv(groups, Path(folder))
            with (Path(folder) / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            row = next(r for r in rows if r['backend'] == 'cpu' and r['metric'] == 'escape_fraction')
            self.assertAlmostEqual(float(row['difference']), -0.1)
            self.assertEqual(row['difference_se'], '')

    def test_recursive_cli_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            nested = root / 'input' / 'nested'
            nested.mkdir(parents=True)
            path = nested / 'summary.json'
            path.write_text(json.dumps(run()), encoding='utf-8')
            self.assertEqual(report.main([str(root / 'input'), '--out', str(root / 'out')]), 0)
            self.assertTrue((root / 'out' / 'inserts_spectrum_per_history.png').is_file())
            bad = run()
            bad['spectrum'] = []
            path.write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'spectrum'):
                report.load_runs([root / 'input'])

    def test_profile_without_timing_is_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            value = run(profile=True, case='water')
            value['transport_s'] = None
            value['total_s'] = None
            (root / 'summary.json').write_text(json.dumps(value), encoding='utf-8')
            groups = report.summarize(report.load_runs([root]))
            self.assertIn('transmission', next(iter(groups.values())))

    def test_histories_are_not_mixed(self):
        groups = report.summarize([run(histories=100), run(histories=200)])
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(metrics['escape_fraction'][2] == 1 for metrics in groups.values()))

    def test_trial_and_matched_gate_must_not_mix(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed, mode in enumerate(('trial', 'matched'), 1):
                (root / mode).mkdir()
                row = run(seed, backend='gate')
                row['datasets'] = {'mode': mode}
                (root / mode / 'summary.json').write_text(json.dumps(row), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '数据集'):
                report.load_runs([root])

    def test_duplicate_seed_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('a', 'b'):
                (root / name).mkdir()
                (root / name / 'summary.json').write_text(json.dumps(run()), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '重复'):
                report.load_runs([root])


if __name__ == '__main__':
    unittest.main()


