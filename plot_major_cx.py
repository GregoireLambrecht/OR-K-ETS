"""Plot the saved paired Job 1 / Job 2 price distortion in physical cx coordinates."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

import seed_plots as sp
import matplotlib.pyplot as plt


def load_panels(seed_dir):
    data = seed_dir / 'data'
    (job1, meta1), (job2, meta2) = (
        sp.load_bank(data, job, 'major_x') for job in ('job1', 'job2')
    )
    for key in ('S', 'bank_salt', 'comp_salt', 'grids'):
        if meta1[key] != meta2[key]:
            raise ValueError(f'{seed_dir}: price banks differ in {key}')
    panels = {}
    for lever in ('c', 'mm'):
        name = f'major_x_{lever}'
        grid = meta1['grids'][name]
        context = job1[f'{name}__G']
        np.testing.assert_array_equal(context, job2[f'{name}__G'])
        p1 = job1[f'{name}__price'].astype(float)
        p2 = job2[f'{name}__price'].astype(float)
        distortion = 100 * (p1 - p2).mean(axis=-1) / p2.mean(axis=-1)
        panels[lever] = grid, context, distortion, meta1['ref']['c']
    return panels


def edges(centers):
    mids = (centers[:-1] + centers[1:]) / 2
    return np.r_[centers[0] - (mids[0] - centers[0]), mids,
                 centers[-1] + (centers[-1] - mids[-1])]


def plot(panels, norm, path):
    sp.ps.apply()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained', sharex=True)
    for ax, (lever, (grid, context, distortion, c_ref)) in zip(axes, panels.items()):
        rows = np.asarray(grid['ylev']) * 100
        y_edges = edges(rows)
        cells, values = [], []
        for iy in range(len(rows)):
            c = context[iy, 0, 0] if lever == 'c' else c_ref
            x_edges = edges(c * np.asarray(grid['xlev']))
            for ix, value in enumerate(distortion[iy]):
                if np.isfinite(value):
                    left = max(0, x_edges[ix])
                    right = x_edges[ix + 1]
                    if ix + 1 == len(distortion[iy]) or not np.isfinite(distortion[iy, ix + 1]):
                        right = min(right, c / grid['s_cap_rows'][iy])
                    cells.append(Rectangle((left, y_edges[iy]), right - left,
                                           y_edges[iy + 1] - y_edges[iy]))
                    values.append(value)
        colors = PatchCollection(cells, cmap=sp.DIV, norm=norm, edgecolor='white', linewidth=0.45)
        colors.set_array(np.asarray(values))
        ax.add_collection(colors)
        ax.set(xlim=(0, 1.4), ylim=(y_edges[0], y_edges[-1]), yticks=rows)
        ax.set_xticks(np.arange(0, 1.41, 0.2))
        ax.grid(False)
        ax.axvline(1, color='white', lw=2.1, zorder=3)
        ax.axvline(1, color=sp.INK, ls='--', lw=1.0, zorder=4)
        ax.set_xlabel(r'Major initial coverage $cx$', fontsize=sp.FS_LAB)
        ax.set_ylabel(sp.LAB[lever][0], fontsize=sp.FS_LAB)
        ax.tick_params(labelsize=sp.FS_TICK)
        sp._spines(ax)
    bar = fig.colorbar(colors, ax=axes, fraction=0.045, pad=0.025)
    bar.set_label(r'Price distortion $\Delta_A$ (%)', fontsize=sp.FS_LAB)
    bar.ax.tick_params(labelsize=sp.FS_TICK)
    sp.ps.save(fig, str(path), check=False)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-dirs', nargs='+', type=Path, required=True)
    args = parser.parse_args()
    by_seed = {path: load_panels(path) for path in args.seed_dirs}
    vmax = max(np.nanmax(np.abs(panel[2])) for panels in by_seed.values() for panel in panels.values())
    norm = Normalize(vmin=-vmax, vmax=vmax)
    for seed_dir, panels in by_seed.items():
        plot(panels, norm, seed_dir / 'figs' / 'major_price_distortion_cx')
