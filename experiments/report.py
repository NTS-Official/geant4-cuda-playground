"""汇总独立运行的光子输运结果。"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.geometry import CASES
BACKENDS = {'cpu', 'cuda', 'gate'}
METHODS = {'dda', 'woodcock', 'local', 'wavefront', 'geant4'}


def load_runs(paths):
    files = set()
    for root in paths:
        if not root.is_dir():
            raise ValueError(f'输入目录不存在：{root}')
        files.update(p.resolve() for p in root.rglob('summary.json'))
    if not files:
        raise ValueError('输入目录中没有找到 summary.json')
    runs = []
    seen = set()
    settings = {}
    scenes = {}
    tables = set()
    gate_datasets = None
    for path in sorted(files):
        try:
            with path.open(encoding='utf-8') as stream:
                run = json.load(stream)
            if not isinstance(run, dict):
                raise ValueError('顶层必须是对象')
            for key, choices in [('case', CASES), ('backend', BACKENDS), ('method', METHODS)]:
                if run[key] not in choices:
                    raise ValueError(f'{key} 无效')
            def integer(value):
                return type(value) is int and value >= 0
            if not integer(run['histories']) or not run['histories']:
                raise ValueError('histories 必须是正整数')
            if not integer(run['seed']):
                raise ValueError('seed 必须是非负整数')
            for key in ('escaped', 'scattered_escaped'):
                value = run[key]
                if key == 'scattered_escaped' and value is None:
                    continue
                if not integer(value) or value > run['histories']:
                    raise ValueError(f'{key} 超出范围')
            if run['scattered_escaped'] is not None and run['scattered_escaped'] > run['escaped']:
                raise ValueError('scattered_escaped 超过 escaped')
            def array(key, length, integer_values=False):
                value = run[key]
                if not isinstance(value, list) or len(value) != length:
                    raise ValueError(f'{key} 必须有 {length} 项')
                if any(not (integer(x) if integer_values else type(x) in (int, float) and math.isfinite(x) and x >= 0) for x in value):
                    raise ValueError(f'{key} 含无效值')
            array('spectrum', 512, True)
            if sum(run['spectrum']) != run['escaped']:
                raise ValueError('spectrum 总数必须等于 escaped')
            if run['backend'] == 'gate':
                datasets = run.get('datasets', {'mode': 'installed'})
                if not isinstance(datasets, dict) or datasets.get('mode') not in ('installed', 'matched', 'trial'):
                    raise ValueError('未知的 GATE 数据集标识')
                if gate_datasets is not None and datasets != gate_datasets:
                    raise ValueError('GATE 数据集版本或校验值不一致，请分开分析')
                gate_datasets = datasets
                run['profile'] = None
            else:
                if run['profile'] is True and 'candidates_by_energy' in run:
                    array('candidates_by_energy', 6, True)
                    array('nulls_by_energy', 6, True)
                    array('crossings_by_stage', 2, True)
                    if sum(run['nulls_by_energy']) != run['null_collisions'] or sum(run['crossings_by_stage']) != run['crossings']:
                        raise ValueError('分组计数与总计数不符')
                if type(run['profile']) is not bool:
                    raise ValueError('profile 必须是布尔值')
                if not integer(run['uncollided']) or run['uncollided'] > run['histories']:
                    raise ValueError('uncollided 超出范围')
                array('first_depth', 200, True)
                array('deposit_keV', 200)
                if run['expected_first_depth'] is not None:
                    array('expected_first_depth', 200)
                expected = run['expected_transmission']
                if expected is not None and (type(expected) not in (int, float) or not math.isfinite(expected) or not 0 <= expected <= 1):
                    raise ValueError('expected_transmission 无效')
                for key in ('side_cm', 'transport_s', 'total_s'):
                    if key != 'side_cm' and run['profile'] and run[key] is None:
                        continue
                    if type(run[key]) not in (int, float) or not math.isfinite(run[key]) or run[key] <= 0:
                        raise ValueError(f'{key} 必须是正有限数')
                if not math.isclose(run['side_cm'], 20):
                    raise ValueError('side_cm 必须为 20')
                for key in ('collisions', 'null_collisions', 'crossings'):
                    if run['profile'] and not integer(run[key]):
                        raise ValueError(f'profile 的 {key} 必须是非负整数')
                    if not run['profile'] and run[key] is not None:
                        raise ValueError(f'计时运行的 {key} 必须为 null')
            identity = tuple(run[k] for k in ('case', 'backend', 'method', 'histories', 'profile', 'seed'))
            scene = (run.get('scene'), run.get('materials'))
            if scenes.setdefault(run['case'], scene) != scene:
                raise ValueError('同一模体的几何或材料定义不一致')
            if run['backend'] != 'gate':
                tables.add(run.get('cross_sections_sha256'))
                if len(tables) > 1:
                    raise ValueError('自研程序使用了不同的截面表')
            config = (run.get('batch'), run.get('device'), run.get('binary_sha256'),
                      run.get('cross_sections_sha256'), run.get('scene'), run.get('materials'))
            if settings.setdefault(identity[:-1], config) != config:
                raise ValueError('同组实验的物理或运行配置不同，请分开汇总')
            if identity in seen:
                raise ValueError(f'重复的运行及 seed：{identity}')
            seen.add(identity)
            runs.append(run)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(f'{path}: {exc}') from exc
    return runs


def statistics(values):
    values = np.asarray(values, dtype=float)
    mean = np.mean(values, axis=0)
    se = np.std(values, axis=0, ddof=1) / math.sqrt(len(values)) if len(values) > 1 else np.full_like(mean, np.nan)
    return mean, se


def summarize(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[tuple(run[k] for k in ('case', 'backend', 'method', 'histories', 'profile'))].append(run)
    result = {}
    for key, group in groups.items():
        case, backend, method, histories, profile = key
        # 同一物理量仅使用计时运行；缺失时才使用计数运行。
        physical = not (profile is True and (case, backend, method, histories, False) in groups)
        measures = {}
        if physical:
            measures['escape_fraction'] = [r['escaped'] / histories for r in group]
            if all(r['scattered_escaped'] is not None and r['escaped'] for r in group):
                measures['scattered_escape_fraction'] = [r['scattered_escaped'] / r['escaped'] for r in group]
            if case in ('inserts', 'no-bone'):
                measures['spectrum_per_history'] = [np.array(r['spectrum']) / histories for r in group]
            if backend != 'gate' and case in ('water', 'layers'):
                measures['transmission'] = [r['uncollided'] / histories for r in group]
                measures['first_depth_per_history'] = [np.array(r['first_depth']) / histories for r in group]
                if all(r['expected_transmission'] is not None for r in group):
                    measures['expected_transmission'] = [r['expected_transmission'] for r in group]
                if all(r['expected_first_depth'] is not None for r in group):
                    measures['expected_first_depth'] = [r['expected_first_depth'] for r in group]
            if backend != 'gate' and case == 'slab':
                measures['deposit_keV_per_history'] = [np.array(r['deposit_keV']) / histories for r in group]
        if backend != 'gate' and profile is False:
            measures['transport_throughput'] = [histories / r['transport_s'] for r in group]
            measures['total_throughput'] = [histories / r['total_s'] for r in group]
            measures['transport_s'] = [r['transport_s'] for r in group]
            measures['total_s'] = [r['total_s'] for r in group]
            baselines = [('cpu', 'dda')]
            if method in ('local', 'wavefront'):
                baselines.append((backend, 'woodcock'))
            if method == 'woodcock' and backend == 'cuda':
                baselines.append(('cuda', 'dda'))
            for device, algorithm in baselines:
                base = (case, device, algorithm, histories, False)
                if base != key and base in groups:
                    times = {r['seed']: r['transport_s'] for r in groups[base]}
                    if times.keys() == {r['seed'] for r in group}:
                        measures[f'speedup_vs_{device}_{algorithm}'] = [
                            times[r['seed']] / r['transport_s'] for r in group]
        if backend != 'gate' and profile is True:
            if all(r['collisions'] + r['null_collisions'] > 0 for r in group):
                measures['null_collision_fraction'] = [r['null_collisions'] / (r['collisions'] + r['null_collisions']) for r in group]
            measures['crossings_per_history'] = [r['crossings'] / histories for r in group]
            if all('crossings_by_stage' in r for r in group):
                measures['crossings_by_stage_per_history'] = [np.asarray(r['crossings_by_stage']) / histories for r in group]
            if method != 'dda' and all('nulls_by_energy' in r for r in group):
                for i in range(6):
                    if all(r['candidates_by_energy'][i] for r in group):
                        measures[f'null_fraction_{100*i}_keV_bin'] = [
                            r['nulls_by_energy'][i] / r['candidates_by_energy'][i] for r in group]
        samples = [r['seed'] for r in group]
        result[key] = {name: (*statistics(values), len(values), dict(zip(samples, values)))
                       for name, values in measures.items()}
    return result


def reference(groups, key, metric):
    case, _, _, histories, _ = key
    candidates = [k for k, values in groups.items() if k[0] == case and k[3] == histories and metric in values]
    for backend, method in [('gate', 'geant4'), ('cpu', 'dda')]:
        matches = [k for k in candidates if k[1:3] == (backend, method)]
        if matches:
            return sorted(matches, key=lambda k: str(k[4]))[0]
    return None


def difference(groups, key, metric):
    """Use paired errors for reused native seeds, independent errors for GATE."""
    ref = reference(groups, key, metric)
    mean, se, _, current = groups[key][metric]
    baseline, ref_se, _, other = groups[ref][metric]
    if 'gate' not in (key[1], ref[1]) and current.keys() & other.keys():
        if current.keys() != other.keys():
            return mean - baseline, np.full_like(mean, np.nan)
        return statistics([np.subtract(value, other[seed]) for seed, value in current.items()])
    return mean - baseline, np.hypot(se, ref_se)


def write_csv(groups, output, gate_mode=''):
    with (output / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'backend', 'method', 'histories', 'profile', 'metric', 'bin', 'n', 'mean', 'se', 'reference_backend', 'reference_method', 'difference', 'difference_se', 'gate_data_mode'])
        for key, metrics in sorted(groups.items(), key=lambda item: str(item[0])):
            for metric, (mean, se, n, _) in metrics.items():
                ref = reference(groups, key, metric) if metric in ('escape_fraction', 'scattered_escape_fraction', 'spectrum_per_history', 'transmission', 'first_depth_per_history', 'deposit_keV_per_history') else None
                if ref is not None and ref != key:
                    delta, uncertainty = difference(groups, key, metric)
                for i, (value, error) in enumerate(zip(np.atleast_1d(mean), np.atleast_1d(se))):
                    diff = diff_se = ''
                    if ref is not None and ref != key:
                        diff = np.atleast_1d(delta)[i]
                        diff_se = np.atleast_1d(uncertainty)[i]
                    def clean(x):
                        return '' if isinstance(x, (float, np.floating)) and not math.isfinite(x) else x
                    writer.writerow([*key, metric, i if np.ndim(mean) else '', n, clean(value), clean(error), ref[1] if ref else '', ref[2] if ref else '', clean(diff), clean(diff_se), gate_mode])


def plot_groups(groups, output, gate_mode=''):
    cases = sorted({key[0] for key in groups})
    for case in cases:
        keys = sorted((k for k in groups if k[0] == case), key=str)
        for metric, title, ylabel in [
            ('transmission', 'Uncollided transmission', 'Fraction per incident photon'),
            ('first_depth_per_history', 'First collision depth', 'Probability per depth bin'),
            ('escape_fraction', 'Escape fraction', 'Fraction per incident photon'),
            ('spectrum_per_history', 'Escaping photon spectrum', 'Escapes per incident photon per keV'),
            ('deposit_keV_per_history', 'Depth energy deposition', 'Deposited energy (keV / incident photon)'),
            ('transport_throughput', 'Transport throughput', 'Histories / s'),
            ('total_throughput', 'End-to-end throughput', 'Histories / s'),
            ('null_collision_fraction', 'Null collision fraction', 'Null / candidate collisions')]:
            selected = [k for k in keys if metric in groups[k]]
            if not selected or (metric == 'escape_fraction' and case not in ('inserts', 'no-bone')):
                continue
            vector = metric in ('first_depth_per_history', 'spectrum_per_history', 'deposit_keV_per_history')
            differences = metric == 'spectrum_per_history' and any(reference(groups, k, metric) not in (None, k) for k in selected)
            fig, axes = plt.subplots(2 if differences else 1, 1, figsize=(9, 7 if differences else 4.8), sharex=differences, squeeze=False)
            ax = axes[0, 0]
            analytic_drawn = False
            for i, key in enumerate(selected):
                mean, se, _, _ = groups[key][metric]
                label = f'{key[1]}/{key[2]}, N={key[3]}'
                if vector:
                    x = np.arange(len(mean)) + (0.5 if metric != 'spectrum_per_history' else 0)
                    if metric != 'spectrum_per_history':
                        x = x / 10
                    line, = ax.plot(x, mean, label=label)
                    if np.all(np.isfinite(se)):
                        ax.fill_between(x, mean - se, mean + se, alpha=.15, color=line.get_color())
                    analytic = 'expected_first_depth' if metric == 'first_depth_per_history' else None
                    if analytic and analytic in groups[key] and not analytic_drawn:
                        ax.plot(x, groups[key][analytic][0], '--', color='black', label='Analytic', zorder=5)
                        analytic_drawn = True
                    if differences:
                        ref = reference(groups, key, metric)
                        if ref is not None and ref != key:
                            d, de = difference(groups, key, metric)
                            axes[1, 0].plot(x, d, color=line.get_color(), label=label)
                            if np.all(np.isfinite(de)):
                                axes[1, 0].fill_between(x, d - de, d + de, color=line.get_color(), alpha=.15)
                else:
                    ax.errorbar(i, mean, yerr=se if np.isfinite(se) else None, fmt='o', label=label)
                    if metric == 'transmission' and 'expected_transmission' in groups[key]:
                        ax.plot(i, groups[key]['expected_transmission'][0], 'x', color='black')
            if metric == 'spectrum_per_history':
                ax.set_yscale('symlog', linthresh=1e-5)
            ax.set_title(f'{case}: {title}')
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.2)
            if vector:
                ax.legend(fontsize='small', loc='upper left', bbox_to_anchor=(1, 1))
            elif metric == 'transmission':
                ax.set_title(f'{case}: {title} (black crosses: analytic)')
            if vector:
                axes[-1, 0].set_xlabel('Energy (keV)' if metric == 'spectrum_per_history' else 'Depth (cm)')
            else:
                ax.set_xticks(range(len(selected)), [f'{k[1]}/{k[2]}\nN={k[3]}' for k in selected], rotation=20, ha='right')
            if differences:
                axes[1, 0].axhline(0, color='black', linewidth=.7)
                axes[1, 0].set_ylabel('Difference from reference')
                axes[1, 0].grid(alpha=.2)
            if gate_mode == 'trial' and any(k[1] == 'gate' for k in selected):
                fig.suptitle('Trial only: GATE with G4EMLOW 9.0', color='darkred')
            fig.tight_layout()
            fig.savefig(output / f'{case}_{metric}.png', dpi=150)
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description='汇总独立模拟并生成图表')
    parser.add_argument('inputs', nargs='+', type=Path, help='递归查找 summary.json 的目录')
    parser.add_argument('--out', required=True, type=Path, help='输出目录')
    args = parser.parse_args(argv)
    try:
        runs = load_runs(args.inputs)
        groups = summarize(runs)
        args.out.mkdir(parents=True, exist_ok=True)
        gate_mode = next((r.get('datasets', {}).get('mode', 'installed') for r in runs
                          if r['backend'] == 'gate'), '')
        write_csv(groups, args.out, gate_mode)
        plot_groups(groups, args.out, gate_mode)
    except (ValueError, OSError) as exc:
        print(f'分析失败：{exc}', file=sys.stderr)
        return 1
    print(f'已分析 {len(runs)} 次运行，输出至 {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

