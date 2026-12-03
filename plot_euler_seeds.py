"""Aggregate the matched market-level Euler diagnostic over training seeds."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

import paper_style as ps


def finite_mean(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values, axis=axis), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def estimate(values):
    mean = finite_mean(values, axis=0)
    n = np.isfinite(values).sum(axis=0)
    variance = np.divide(np.nansum((values - mean)**2, axis=0), n - 1,
                         out=np.full(mean.shape, np.nan), where=n > 1)
    return 100 * mean, 100 * t.ppf(0.975, n - 1) * np.sqrt(variance / np.maximum(n, 1)), n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 42])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    color = '#8900e1'
    results = {}
    ps.apply()
    for suffix in ('', '_last50'):
        banks = [np.load(args.inputs / f'seed{s}' / f'euler_prior{suffix}.npz') for s in args.seeds]
        for bank in banks[1:]:
            for key in ('gamma', 'market_component_keys', 'verify_seed', 'edges', 'interior_margin'):
                np.testing.assert_array_equal(bank[key], banks[0][key], err_msg=key)
        edges = banks[0]['edges']
        centers = (edges[:-1] + edges[1:]) / 2
        for mode, axis in (('ms', 1), ('sm', 0)):
            fig, (daily, bins) = plt.subplots(2, 1, figsize=(8, 7))
            for j in (0, 2):
                for panel in ('day', 'bin'):
                    values = np.stack([b[f'market_{panel}_type{j}'] for b in banks])
                    mean, half, count = estimate(finite_mean(values, axis=axis))
                    results[f'prior{suffix}_{mode}_{panel}_type{j}'] = np.column_stack((mean, half, count))
            for panel, ax in (('day', daily), ('bin', bins)):
                mean, half, count = results[f'prior{suffix}_{mode}_{panel}_type2'].T
                if panel == 'day':
                    days = np.arange(1, len(mean))
                    ax.plot(days, mean[1:], color=color)
                    ax.fill_between(days, mean[1:] - half[1:], mean[1:] + half[1:], color=color, alpha=0.16)
                else:
                    ax.errorbar(centers, mean, yerr=half, color=color, marker='o',
                                markersize=4, capsize=2)
            for ax in (daily, bins):
                ax.axhline(0, color='0.25', lw=0.8)
                ax.set_ylabel('Mean next-day price change\n/ average price (%)')
                ax.spines[['top', 'right']].set_visible(False)
            margin = float(banks[0]['interior_margin'])
            for v in (-margin, margin):
                bins.axvline(v, color='0.5', lw=0.8, ls=':')
            daily.set(xlabel='Trading day', xlim=(1, banks[0]['A'].shape[1] - 1))
            bins.set_xlabel(r'Current order / trading capacity ($f/C^f$)')
            fig.text(0.5, 0.015,
                     r'Price changes are divided by the average price through the current day.'
                     '\n' r'Dotted lines mark $|f|/C^f=0.9$, the trading-capacity threshold for interior orders.'
                     '\n' r'Interior orders also require $f\geq-0.9\theta_t$ and a full fill.',
                     ha='center', va='bottom', fontsize=9)
            fig.tight_layout(rect=(0, 0.095, 1, 1))
            ps.save(fig, str(args.out / f'euler_prior{suffix}_{mode}'), check=False)
            plt.close(fig)
        for bank in banks:
            bank.close()
    np.savez_compressed(args.out / 'euler_seed_aggregation.npz', **results)
    (args.out / 'euler_seed_aggregation.json').write_text(json.dumps({
        'seeds': args.seeds, 'interval': 'pointwise Student t 95%',
        'ms': 'market means per seed, then uncertainty across seed means',
        'sm': 'seed means per matched market, then uncertainty across market means',
        'missing': 'a market with no eligible orders contributes only for seeds with eligible orders',
        'columns': ['mean_percent', 'ci95_half_width_percentage_points', 'units_in_interval'],
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
