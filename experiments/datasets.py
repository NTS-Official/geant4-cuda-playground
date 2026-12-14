"""Offline datasets for the single-threaded EM-only GATE experiment."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
import tarfile
import tempfile


@dataclass(frozen=True)
class Archive:
    filename: str
    folder: str

    def locate(self, root):
        direct = root / self.filename
        if direct.is_file():
            return direct
        family = self.filename.partition('.')[0]
        return root / family / self.filename


def select_archives(root, mode):
    if mode not in ('matched', 'trial'):
        raise ValueError(f'Unknown dataset mode: {mode}')
    em = '9.0' if mode == 'trial' else '8.8'
    packages = {
        'G4LEDATA': Archive(f'G4EMLOW.{em}.tar.gz', f'G4EMLOW{em}'),
        'G4ENSDFSTATEDATA': Archive('G4ENSDFSTATE.3.0.tar.gz', 'G4ENSDFSTATE3.0'),
        'G4LEVELGAMMADATA': Archive('G4PhotonEvaporation.6.1.2.tar.gz', 'PhotonEvaporation6.1.2'),
        'G4PIIDATA': Archive('G4PII.1.3.tar.gz', 'G4PII1.3'),
        'G4PARTICLEXSDATA': Archive('G4PARTICLEXS.4.2.tar.gz', 'G4PARTICLEXS4.2'),
    }
    missing = [a.filename for a in packages.values() if not a.locate(root).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing in {root}: {", ".join(missing)}')
    return packages


def unpack(root, archive):
    src = archive.locate(root)
    with src.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    cache = root / 'unpacked'
    dest = cache / archive.folder
    stamp = dest / '.archive-sha256'
    if dest.exists():
        if not stamp.is_file() or stamp.read_text(encoding='ascii') != digest:
            raise ValueError(f'Unverified or changed dataset: {dest}; use a fresh directory')
        return dest, digest
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        folder = Path(tmp) / archive.folder
        with tarfile.open(src, 'r:gz') as data:
            for item in data:
                parts = Path(item.name).parts
                if (not parts or parts[0] != archive.folder or '..' in parts or ':' in item.name
                        or '\\' in item.name or not (item.isdir() or item.isfile())):
                    raise ValueError(f'Unexpected entry in {src.name}: {item.name}')
                data.extract(item, tmp, filter='data')
        if not folder.is_dir() or not any(folder.iterdir()):
            raise ValueError(f'Empty dataset: {src.name}')
        (folder / stamp.name).write_text(digest, encoding='ascii')
        folder.rename(dest)
    return dest, digest


def native_path(path):
    # Windows Geant4 uses narrow C++ paths; Python uses Unicode paths.
    absolute = str(path.resolve())
    if os.name != 'nt' or absolute.isascii():
        return absolute
    if Path(absolute).drive == Path.cwd().drive:
        relative = os.path.relpath(absolute)
        if relative.isascii():
            return relative
    import ctypes
    short = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetShortPathNameW(absolute, short, len(short))
    if not 0 < length < len(short) or not short.value.isascii():
        raise ValueError('Use an ASCII dataset path on Windows (8.3 short names unavailable)')
    return short.value


def setup_local_datasets(root, mode):
    """Configure only the current GATE CLI process before any native import."""
    import sys
    if 'opengate_core' in sys.modules:
        raise RuntimeError('Start a new process before switching Geant4 datasets')
    paths, checksums = {}, {}
    for key, archive in select_archives(root, mode).items():
        folder, checksums[archive.filename] = unpack(root, archive)
        paths[key] = native_path(folder)
    # opengate-core 10.1.2 otherwise downloads and overrides all data paths.
    os.environ.update(paths, GATEONRTD='1')
    return {'mode': mode, 'sha256': checksums}

