import tempfile
import unittest
from pathlib import Path

from experiments.datasets import select_archives


class DatasetTests(unittest.TestCase):
    def test_newer_emlow_requires_explicit_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for file in ('G4EMLOW.9.0', 'G4PhotonEvaporation.6.1.2', 'G4PII.1.3',
                         'G4ENSDFSTATE.3.0', 'G4PARTICLEXS.4.2'):
                (root / f'{file}.tar.gz').touch()
            with self.assertRaisesRegex(FileNotFoundError, 'G4EMLOW.8.8'):
                select_archives(root, 'matched')
            self.assertEqual(select_archives(root, 'trial')['G4LEDATA'].folder, 'G4EMLOW9.0')
            (root / 'G4EMLOW.8.8.tar.gz').touch()
            self.assertEqual(select_archives(root, 'matched')['G4LEDATA'].folder, 'G4EMLOW8.8')

    def test_versioned_emlow_subdirectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'G4EMLOW').mkdir()
            for file in ('G4PhotonEvaporation.6.1.2', 'G4PII.1.3', 'G4ENSDFSTATE.3.0', 'G4PARTICLEXS.4.2'):
                (root / f'{file}.tar.gz').touch()
            for version, mode in [('8.8', 'matched'), ('9.0', 'trial')]:
                (root / 'G4EMLOW' / f'G4EMLOW.{version}.tar.gz').touch()
                self.assertEqual(select_archives(root, mode)['G4LEDATA'].folder, f'G4EMLOW{version}')

    def test_missing_packages_are_reported_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as error:
                select_archives(Path(tmp), 'matched')
            self.assertIn('G4ENSDFSTATE.3.0.tar.gz', str(error.exception))
            self.assertIn('G4EMLOW.8.8.tar.gz', str(error.exception))
