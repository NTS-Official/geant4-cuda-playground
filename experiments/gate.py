"""OpenGATE reference for the heterogeneous 511 keV photon experiment."""

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile
import time

from experiments.datasets import setup_local_datasets

ENERGY_TOLERANCE_KEV = 1e-4
BOUNDARY_TOLERANCE_MM = 1e-5


def summarize(records, case, histories, seed, side_cm=20.0):
    """Select the first primary-gamma crossing of the outer cube per event.

    Records are in simulation order; positions are world coordinates in mm and
    energies are in MeV, as written by GATE's phase-space ROOT actor.
    """
    spectrum = [0] * 512
    seen = set()
    half_mm = side_cm * 5.0
    for row in records:
        particle = row['ParticleName']
        if isinstance(particle, bytes):
            particle = particle.decode('ascii')
        if particle != 'gamma' or int(row['ParentID']) != 0:
            continue
        pos = [float(row[f'PrePosition_{axis}']) for axis in 'XYZ']
        if not all(math.isfinite(p) for p in pos):
            raise ValueError('非有限的出界位置')
        if not (all(abs(p) <= half_mm + BOUNDARY_TOLERANCE_MM for p in pos)
                and any(abs(abs(p) - half_mm) <= BOUNDARY_TOLERANCE_MM for p in pos)):
            continue
        event = int(row['EventID'])
        if event in seen:
            continue
        energy = float(row['PreKineticEnergy']) * 1000.0
        if not math.isfinite(energy) or energy < 0 or energy > 511 + ENERGY_TOLERANCE_KEV:
            raise ValueError(f'事件 {event} 的初级光子能量异常：{energy} keV')
        index = 511 if abs(energy - 511) <= ENERGY_TOLERANCE_KEV else math.floor(energy)
        spectrum[index] += 1
        seen.add(event)
    if len(seen) > histories:
        raise ValueError('初级光子出界事件数超过发射历史数')
    return {'case': case, 'backend': 'gate', 'method': 'geant4',
            'histories': histories, 'seed': seed, 'escaped': len(seen),
            'spectrum': spectrum, 'scattered_escaped': None}


def check_gate_data(dataset_dir, mode):
    """Inspect the installed package's own dataset manifest before importing it."""
    try:
        versions = {name: importlib.metadata.version(name) for name in ('opengate', 'opengate-core')}
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError('缺少 OpenGATE 10.1.2 或 opengate-core；请先自行准备环境') from exc
    if any(v != '10.1.2' for v in versions.values()):
        raise RuntimeError(f'需要 OpenGATE 和 opengate-core 10.1.2，实际为 {versions}')
    if 'GATEONRTD' in os.environ:
        raise RuntimeError('请移除 GATEONRTD 环境变量后运行，以便 OpenGATE 设置数据路径')
    if dataset_dir is not None:
        return versions, setup_local_datasets(dataset_dir, mode)
    spec = importlib.util.find_spec('opengate_core')
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError('找不到 opengate_core 安装目录')
    setup = Path(next(iter(spec.submodule_search_locations))) / 'g4DataSetup.py'
    manifest = runpy.run_path(str(setup))
    missing = [str(path) for path in manifest['get_g4_data_paths']().values()
               if not path.is_dir() or not any(path.iterdir())]
    if missing:
        raise RuntimeError('Geant4 数据缺失或目录为空，请先自行准备数据，程序不会下载：\n' + '\n'.join(missing))
    return versions, {'mode': 'installed'}


def run_gate(case, histories, seed, out, *, dataset_dir=None, mode='matched'):
    if out.exists():
        raise FileExistsError(f"请指定新目录：{out}")
    if mode == 'trial':
        if dataset_dir is None:
            raise ValueError('试跑需要 --datasets 指定离线目录')
        print('仅试跑：G4EMLOW 9.0 与此版本 Geant4 推荐的 8.8 不同。', file=sys.stderr)
    versions, datasets = check_gate_data(dataset_dir, mode)
    from experiments.geometry import geometry
    from experiments.materials import MATERIALS
    import opengate as gate
    import uproot

    scene = geometry(case)
    side = float(scene['side_cm'])
    if side != 20.0:
        raise ValueError('实验 B 的立方体边长必须为 20 cm')
    boxes = scene['boxes']
    for i, box in enumerate(boxes):
        lo, hi = box['low_cm'], box['high_cm']
        if box['material'] not in (1, 2) or len(lo) != 3 or len(hi) != 3:
            raise ValueError(f'插块 {i} 定义无效')
        if any(not (0 < float(a) < float(b) < side) for a, b in zip(lo, hi)):
            raise ValueError(f'插块 {i} 必须严格位于模体内部且具有正体积')
        if all(a <= side / 2 <= b for a, b in zip(lo, hi)):
            raise ValueError('光源必须位于水中')
        for other in boxes[:i]:
            if all(max(a, c) < min(b, d) for a, b, c, d in
                   zip(lo, hi, other['low_cm'], other['high_cm'])):
                raise ValueError(f'插块 {i} 与其他插块重叠')

    with tempfile.TemporaryDirectory(prefix='gate_reference_') as tmp:
        sim = gate.Simulation()
        sim.number_of_threads = 1
        sim.random_seed = seed
        sim.output_dir = tmp
        cm, kev = gate.g4_units.cm, gate.g4_units.keV
        database = sim.volume_manager.material_database
        for material in MATERIALS:
            fractions = material['fractions']
            database.add_material_weights(material['name'], list(fractions), list(fractions.values()),
                                          material['density'] * gate.g4_units.g_cm3)
        sim.world.size = [2 * side * cm] * 3
        sim.world.material = 'G4_Galactic'
        phantom = sim.add_volume('Box', 'phantom')
        phantom.size = [side * cm] * 3
        phantom.material = MATERIALS[0]['name']
        for i, box in enumerate(boxes):
            volume = sim.add_volume('Box', f'insert_{i}')
            volume.mother = phantom.name
            volume.material = MATERIALS[box['material']]['name']
            volume.size = [(b - a) * cm for a, b in zip(box['low_cm'], box['high_cm'])]
            volume.translation = [((a + b) / 2 - side / 2) * cm
                                  for a, b in zip(box['low_cm'], box['high_cm'])]
        source = sim.add_source('GenericSource', 'source')
        source.particle = 'gamma'
        source.number_of_primaries = histories
        source.position.type = 'point'
        source.position.translation = [0, 0, 0]
        source.direction.type = 'iso'
        source.energy.type = 'mono'
        source.energy.mono = 511 * kev
        sim.physics_manager.physics_list_name = 'G4EmStandardPhysics_option4'
        sim.physics_manager.global_production_cuts.all = 1 * gate.g4_units.mm
        actor = sim.add_actor('PhaseSpaceActor', 'escape')
        actor.attached_to = 'world'
        actor.steps_to_store = 'all'
        actor.attributes = ['EventID', 'ParentID', 'ParticleName', 'PreKineticEnergy', 'PrePosition']
        actor.output_filename = 'escape.root'
        start = time.perf_counter()
        sim.run()
        gate_run_s = time.perf_counter() - start
        with uproot.open(Path(tmp) / 'escape.root') as root:
            tree = root['escape']
            def records():
                for batch in tree.iterate(actor.attributes[:4] + [f'PrePosition_{x}' for x in 'XYZ'],
                                          library='np', step_size='32 MB'):
                    for i in range(len(batch['EventID'])):
                        yield {key: values[i] for key, values in batch.items()}
            result = summarize(records(), case, histories, seed, side)
        if histories >= 1000 and not result['escaped']:
            raise RuntimeError('没有记录到初级光子出界，请检查相空间位置和分支')
        result.update({'datasets': datasets, 'gate_run_s': gate_run_s, 'opengate_versions': versions, 'physics_list': 'G4EmStandardPhysics_option4',
                       'production_cut_mm': 1, 'threads': 1, 'scene': scene, 'materials': MATERIALS,
                       'atomic_deexcitation': 'physics-list default', 'rayleigh': 'physics-list default'})
        out.mkdir(parents=True, exist_ok=False)
        (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='实验 B 的 OpenGATE 参考模拟')
    parser.add_argument('--case', required=True, choices=['inserts', 'no-bone'])
    parser.add_argument('--histories', required=True, type=int)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--datasets', type=Path, help='离线数据包目录，例如 g4datasets')
    parser.add_argument('--data-mode', choices=('matched', 'trial'), default='matched',
                        help='matched 使用 G4EMLOW 8.8；trial 仅用 9.0 试跑')
    args = parser.parse_args()
    if args.histories <= 0 or args.seed <= 0:
        parser.error('--histories 和 --seed 必须为正整数')
    try:
        run_gate(args.case, args.histories, args.seed, args.out, dataset_dir=args.datasets, mode=args.data_mode)
    except (RuntimeError, ValueError, ImportError, OSError, tarfile.TarError, EOFError) as exc:
        parser.exit(1, f'错误：{exc}\n')


if __name__ == '__main__':
    main()
