"""Keep MSVC response files written by nvcc free of non-ASCII paths."""
import shutil
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='photon_') as tmp:
    work = Path(tmp)
    if not str(work).isascii():
        raise SystemExit('Set TEMP and TMP to a writable ASCII path for nvcc.')
    shutil.copyfile(root / 'CMakeLists.txt', work / 'CMakeLists.txt')
    shutil.copytree(root / 'src', work / 'src')
    for command in (['cmake', '-S', '.', '-B', 'out', '-G', 'Ninja',
                     '-DCMAKE_BUILD_TYPE=Release', '-DPHOTON_CUDA=ON'],
                    ['cmake', '--build', 'out']):
        subprocess.run(command, cwd=work, check=True)
    (root / 'build').mkdir(exist_ok=True)
    for name in ('photon.exe', 'photon_gpu.exe'):
        shutil.copyfile(work / 'out' / name, root / 'build' / name)
