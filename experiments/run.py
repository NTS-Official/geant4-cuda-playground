"""Run reproducible CPU/CUDA jobs; no OpenGATE import or network required."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.geometry import CASES, geometry, reference

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('dda', 'woodcock', 'local', 'wavefront')
SOURCES = ('beam', 'point', 'broad')


def native_input(scene, table, job):
    if (scene['cells'], scene['side_cm']) != (200, 20.):
        raise ValueError('Native grid must be 200 cells across 20 cm')
    if table.shape != (502, 3, 2) or not np.isfinite(table).all() or np.any(table < 0):
        raise ValueError('Expected finite nonnegative 502 x 3 x 2 cross sections')
    header = [1, SOURCES.index(scene['source']), METHODS.index(job['method']), job['histories'],
              job['seed'], job['batch'], int(job['profile']), len(scene['boxes'])]
    for box in scene['boxes']:
        faces = np.array(box['low_cm'] + box['high_cm']) * scene['cells'] / scene['side_cm']
        if not np.allclose(faces, np.rint(faces), atol=1e-9, rtol=0):
            raise ValueError('Insert boundaries must coincide with voxel faces')
        header += [box['material'], *np.rint(faces).astype(int)]
    return (' '.join(map(str, header)) + '\n' + ' '.join(map(str, table.ravel().tolist()))).encode('ascii')


def simulate(table, scene, *, backend, method, histories, seed, batch, profile):
    """Run one independent process. The outer timer includes process startup and warm-up."""
    if backend not in ('cpu', 'cuda') or (backend == 'cpu' and method == 'wavefront'):
        raise ValueError(f'Unsupported backend/method: {backend}:{method}')
    job = dict(backend=backend, method=method, histories=histories, seed=seed, batch=batch, profile=profile)
    payload = native_input(scene, table, job)
    exe = 'photon_gpu' if backend == 'cuda' else 'photon'
    path = ROOT / 'build' / (exe + ('.exe' if os.name == 'nt' else ''))
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; build the {backend} target first')
    start = time.perf_counter()
    proc = subprocess.run([path], input=payload, capture_output=True)
    elapsed = time.perf_counter() - start
    if proc.returncode:
        raise RuntimeError(f'{exe} exit {proc.returncode}: {proc.stderr.decode(errors="replace")}')
    row = json.loads(proc.stdout)
    if (not isinstance(row, dict) or len(row['spectrum']) != 512 or len(row['first_depth']) != 200
            or len(row['deposit_keV']) != 200 or row['transport_s'] <= 0
            or sum(row['spectrum']) != row['escaped']
            or sum(row['first_depth']) + row['uncollided'] != histories
            or row['uncollided'] + row['scattered_escaped'] != row['escaped']
            or not np.isclose(row['escaped_keV'] + sum(row['deposit_keV']), histories * 511, rtol=1e-12)):
        raise ValueError(f'{exe}: invalid scores or timing')
    transmission, depth = reference(scene, table)
    return dict(row, **job, case=scene['case'], scene=scene, side_cm=scene['side_cm'],
                expected_transmission=transmission, expected_first_depth=depth, total_s=elapsed,
                binary_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def jobs(args):
    for case in args.case:
        for n in args.histories:
            for seed in range(args.seed, args.seed + args.repeats):
                for engine in args.engine:
                    backend, method = engine.split(':')
                    for profile in ([False, True] if args.mode == 'both' else [args.mode == 'profile']):
                        label = 'profile' if profile else 'timed'
                        target = args.out / case / f'{backend}-{method}' / f'{n}-{seed}-{label}'
                        yield target, case, dict(backend=backend, method=method, seed=seed,
                                                 histories=n, batch=args.batch, profile=profile)


def main():
    engines = [f'{b}:{m}' for b in ('cpu', 'cuda') for m in METHODS if b != 'cpu' or m != 'wavefront']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', nargs='+', choices=CASES, default=['water', 'layers', 'inserts'])
    parser.add_argument('--engine', nargs='+', choices=engines, default=['cpu:dda', 'cpu:woodcock'])
    parser.add_argument('--histories', nargs='+', type=int, default=[10000])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--batch', type=int, default=65536)
    parser.add_argument('--mode', choices=['timed', 'profile', 'both'], default='timed')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.batch <= 1048576 and 1 <= args.repeats <= 1000
            and 1 <= args.seed <= 2**32 - args.repeats and all(1 <= n <= 10**9 for n in args.histories)):
        parser.error('Check batch [1,1048576], histories [1,1e9], repeats [1,1000], and positive uint32 seeds')
    for values in (args.engine, args.case, args.histories):
        if len(values) != len(set(values)):
            parser.error('Repeated case, engine or history count')
    from experiments.materials import MATERIALS, cross_sections
    table = np.asarray(cross_sections(), dtype='<f8', order='C')
    args.out.mkdir(parents=True, exist_ok=False)
    np.save(args.out / 'cross_sections.npy', table, allow_pickle=False)
    metadata = dict(schema=1, materials=MATERIALS, energy_keV=511, cutoff_keV=10,
                    cross_sections_sha256=hashlib.sha256(table.tobytes()).hexdigest(),
                    cpu=platform.processor(), system=platform.platform(), python=sys.version,
                    command=sys.argv, numpy=np.__version__)
    for target, case, job in jobs(args):
        row = simulate(table, geometry(case), **job)
        target.mkdir(parents=True)
        (target / 'summary.json').write_text(json.dumps(dict(row, **metadata), ensure_ascii=False,
                                                       allow_nan=False, indent=2) + '\n', encoding='utf-8')
        print(f"{target}: escaped={row['escaped']}/{row['histories']}", flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f'Run failed: {exc}') from exc
