"""Rebuild the paper figures and tables from the December 2026 experiment runs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments import report
from matplotlib import pyplot as plt

MILLION = 1_000_000
PHANTOMS = {'inserts': '含骨', 'no-bone': '无骨'}
GPU = {'dda': 'GPU DDA', 'woodcock': '全局 Woodcock', 'local': '局部 Woodcock', 'wavefront': 'Wavefront'}
COLORS = ('#3065ab', '#cb4b16', '#14806b', '#824699')


def check_campaign(runs):
    """Reject missing groups, duplicate experiments, and trial reference data."""
    expected = set()
    for case in ('water', 'layers', 'slab'):
        for backend, method in [('cpu', 'dda'), ('cuda', 'dda'), ('cuda', 'woodcock'), ('cuda', 'local')]:
            expected.update((case, backend, method, MILLION, False, seed) for seed in range(3101, 3106))
    for method in ('dda', 'woodcock'):
        expected.update(('layers', 'cuda', method, 10*MILLION, False, seed) for seed in range(6101, 6106))
    for case in PHANTOMS:
        expected.update((case, 'gate', 'geant4', MILLION, None, seed) for seed in range(5101, 5106))
        for n, seeds in [(1, range(4101, 4106)), (10, range(7101, 7106)), (100, range(7101, 7104))]:
            if n < 100:
                expected.update((case, 'cpu', 'dda', n*MILLION, False, seed) for seed in seeds)
            for method in GPU:
                expected.update((case, 'cuda', method, n*MILLION, False, seed) for seed in seeds)
                if n == 1:
                    expected.update((case, 'cuda', method, MILLION, True, seed) for seed in seeds)
    for run in runs:
        key = tuple(run[k] for k in ('case', 'backend', 'method', 'histories', 'profile', 'seed'))
        if key not in expected:
            raise ValueError(f'计划外记录：{key}')
        expected.remove(key)
        if run['backend'] == 'gate' and run.get('datasets', {}).get('mode') != 'matched':
            raise ValueError(f'参考端数据版本不匹配：{key}')
    if expected:
        raise ValueError(f'缺少 {len(expected)} 条记录，例如 {next(iter(expected))}')


def write_integrals(groups, output):
    """Sum correlated bins within each seed before estimating standard errors."""
    with (output / 'integrals.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'quantity', 'start_bin', 'stop_exclusive', 'reference', 'ref_mean',
                         'ref_se', 'woodcock_mean', 'woodcock_se', 'difference', 'difference_se'])
        for case in [*PHANTOMS, 'slab']:
            if case == 'slab':
                metric, base = 'deposit_keV_per_history', ('cpu', 'dda', False)
                edges = [0, 50, 110, 150, 200]
            else:
                metric, base = 'spectrum_per_history', ('gate', 'geant4', None)
                edges = [0, 100, 170, 200, 400, 511, 512]
            a = groups[case, 'cuda', 'woodcock', MILLION, False][metric][3]
            b = groups[case, base[0], base[1], MILLION, base[2]][metric][3]
            for lo, hi in [*zip(edges, edges[1:]), (0, edges[-1])]:
                x = np.array([a[s][lo:hi].sum() for s in sorted(a)])
                y = np.array([b[s][lo:hi].sum() for s in sorted(b)])
                mx, sx = report.statistics(x)
                my, sy = report.statistics(y)
                error = report.statistics(x-y)[1] if a.keys() == b.keys() else np.hypot(sx, sy)
                writer.writerow([case, metric, lo, hi, base[0], my, sy, mx, sx, mx-my, error])


def write_timings(groups, output):
    """Keep per-seed times visible when the machine slows down between repeats."""
    with (output / 'timings.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'backend', 'method', 'histories', 'seed', 'transport_s', 'total_s',
                         'total_speedup_vs_cpu_dda'])
        for (case, backend, method, n, profile), metrics in sorted(groups.items()):
            if case not in PHANTOMS or profile is not False:
                continue
            baseline = groups.get((case, 'cpu', 'dda', n, False))
            for seed, core in sorted(metrics['transport_s'][3].items()):
                total = metrics['total_s'][3][seed]
                ratio = baseline['total_s'][3][seed] / total if baseline and backend == 'cuda' else ''
                writer.writerow([case, backend, method, n, seed, core, total, ratio])


def plot_physics(groups):
    fig, ((trans, spectrum), (residual, delta)) = plt.subplots(
        2, 2, figsize=(10, 5.6), sharex='col', height_ratios=[2, 1], layout='constrained')
    depth = np.arange(1, 201) / 10
    for case, name, color in [('water', '均匀水', COLORS[0]), ('layers', '分层', COLORS[1])]:
        measures = groups[case, 'cuda', 'woodcock', MILLION, False]
        theory = 1 - np.cumsum(measures['expected_first_depth'][0])
        samples = np.array(list(measures['first_depth_per_history'][3].values()))
        mean, se = report.statistics(1 - samples.cumsum(axis=1))
        keep = np.arange(9, len(depth), 10)
        trans.plot(depth, theory, color=color, label=f'{name}解析')
        trans.errorbar(depth[keep], mean[keep], yerr=se[keep], fmt='o', ms=4, mfc='white', color=color)
        residual.errorbar(depth[keep], 100*(mean-theory)[keep], yerr=100*se[keep], fmt='o-',
                          lw=1, ms=3, capsize=2, color=color)
    trans.set(title='A   未碰撞透射率（圆点为模拟值）', ylabel='透射率')
    residual.set(xlabel='深度（cm）', ylabel='模拟 − 解析（百分点）', xticks=[0, 5, 10, 15, 20])
    key = ('inserts', 'cuda', 'woodcock', MILLION, False)
    metric = 'spectrum_per_history'
    for group, label, color in [(key, '全局 Woodcock', COLORS[1]),
                                (report.reference(groups, key, metric), 'OpenGATE', COLORS[0])]:
        spectrum.plot(groups[group][metric][0], lw=1.3, color=color, label=label, alpha=.85)
    spectrum.set(title='B   含骨模体出射谱', ylabel='每入射光子每 keV 的出射数', ylim=(1e-7, 1), yscale='log')
    diff, se = report.difference(groups, key, metric)
    delta.fill_between(np.arange(len(diff)), (diff-se)*1e6, (diff+se)*1e6, color=COLORS[0], alpha=.22)
    delta.plot(diff*1e6, lw=1, color=COLORS[0])
    delta.set_yscale('symlog', linthresh=65)
    delta.set_yticks([-1000, -100, 0, 100], ['−1000', '−100', '0', '100'])
    delta.set(xlabel='能量（keV）', ylabel='每百万光子每箱差值', xticks=[0, 100, 200, 300, 400, 511])
    for ax in (residual, delta):
        ax.axhline(0, color='#3a4652', lw=.7)
    for ax in (trans, spectrum):
        ax.legend(frameon=False, loc='upper left' if ax is spectrum else 'upper right')
    return fig


def plot_throughput(groups):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), sharex=True, sharey=True, layout='constrained')
    for col, (case, title) in enumerate(PHANTOMS.items()):
        for row, (metric, timing) in enumerate([('transport_throughput', '核心输运'), ('total_throughput', '端到端')]):
            ax = axes[row, col]
            for (method, label), color, marker in zip(GPU.items(), COLORS, 'os^D'):
                values = [groups[case, 'cuda', method, n*MILLION, False][metric][:2] for n in (1, 10, 100)]
                mean, se = np.array(values).T / MILLION
                ax.errorbar([0, 1, 2], mean, yerr=se, fmt=marker+'-', ms=5, capsize=3, lw=1.4,
                            markerfacecolor='white', color=color, label=label)
            ax.set(title=f'{title} · {timing}', xticks=[0, 1, 2], xticklabels=['100 万', '1000 万', '1 亿'],
                   xlim=(-.12, 2.12), ylim=(0, 47))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncols=4, loc='outside upper center', frameon=False)
    fig.supylabel('吞吐量（百万条历史 / 秒）', fontsize=11)
    fig.supxlabel('每次运行的光子数', fontsize=11)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = report.load_runs([args.root])
    check_campaign(runs)
    groups = report.summarize(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    report.write_csv(groups, args.out, 'matched')
    write_integrals(groups, args.out)
    write_timings(groups, args.out)
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': .18, 'axes.axisbelow': True, 'pdf.fonttype': 42})
    for name, plot in [('physics', plot_physics), ('throughput', plot_throughput)]:
        fig = plot(groups)
        fig.savefig(args.out / f'{name}.png', dpi=175)
        fig.savefig(args.out / f'{name}.pdf')
        plt.close(fig)
    print(f'{len(runs)} runs, {len(groups)} groups -> {args.out}')
