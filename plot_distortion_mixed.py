"""Plot coverage in cx and financial-institution share in x from saved replacement results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

import paper_style as ps
import seed_plots as sp


def edges(centers):
    centers = np.asarray(centers)
    mids = (centers[:-1] + centers[1:]) / 2
    return np.r_[centers[0] - (mids[0] - centers[0]), mids,
                 centers[-1] + (centers[-1] - mids[-1])]


def coverage_panel(ax, grid, context, values, half, norm):
    rows = 100 * np.asarray(grid['ylev'])
    yedges = edges(rows)
    patches, colors = [], []
    for iy, row in enumerate(values):
        coverage = context[iy, 0, 0]
        xlev = np.asarray(grid['xlev'])
        xedges = edges(coverage * xlev)
        for ix, value in enumerate(row):
            if not np.isfinite(value):
                continue
            left = max(0, xedges[ix])
            right = xedges[ix + 1]
            if ix + 1 == len(row) or not np.isfinite(row[ix + 1]):
                right = min(right, coverage / grid['s_cap_rows'][iy])
            patches.append(Rectangle((left, yedges[iy]), right - left,
                                     yedges[iy + 1] - yedges[iy]))
            colors.append(value)
            if abs(value) > half[iy, ix]:
                ax.plot(coverage * xlev[ix], rows[iy], 'o', color=sp.INK,
                        markeredgecolor='white', markeredgewidth=0.35,
                        markersize=2.5, zorder=3)
    mesh = PatchCollection(patches, cmap=sp.DIV, norm=norm,
                           edgecolor='white', linewidth=0.45)
    mesh.set_array(np.asarray(colors))
    ax.add_collection(mesh)
    ax.set(xlim=(0, 1.4), ylim=(yedges[0], yedges[-1]), yticks=rows)
    ax.set_xticks(np.arange(0, 1.41, 0.2))
    ax.axvline(1, color='white', lw=2.1, zorder=3)
    ax.axvline(1, color=sp.INK, ls='--', lw=1.0, zorder=4)
    ax.set_xlabel(r'Major initial coverage $cx$', fontsize=sp.FS_LAB)
    ax.set_ylabel(sp.LAB['c'][0], fontsize=sp.FS_LAB)
    return mesh


def financial_panel(ax, grid, values, half, norm):
    im = ax.imshow(values, origin='lower', cmap=sp.DIV, norm=norm,
                   aspect='auto', interpolation='none')
    for iy, row in enumerate(values):
        for ix, value in enumerate(row):
            if not np.isfinite(value):
                ax.add_patch(Rectangle((ix - 0.5, iy - 0.5), 1, 1,
                                       facecolor='white', edgecolor='#8a8a8a',
                                       hatch='///', lw=0, zorder=2))
                continue
            ink = 'white' if abs(value) > 0.45 * norm.vmax else sp.INK
            ax.text(ix, iy + 0.13, f'{value:+.1f}', ha='center', va='center',
                    fontsize=8.5, color=ink, zorder=4,
                    fontweight='bold' if abs(value) > half[iy, ix] else 'normal')
            ax.text(ix, iy - 0.21, f'±{half[iy, ix]:.1f}', ha='center', va='center',
                    fontsize=7, color=ink, zorder=4)
    xlev = np.asarray(grid['xlev'])
    for ix in np.flatnonzero(np.isclose(xlev, 1)):
        for boundary in (ix - 0.5, ix + 0.5):
            ax.axvline(boundary, color=sp.INK, ls='--', lw=1.2, zorder=3)
    ticks = np.arange(0, len(xlev), 2)
    ax.set_xticks(ticks, [f'{xlev[i]:.1f}' for i in ticks])
    ax.set_yticks(np.arange(len(grid['ylev'])),
                  [f'{100 * y:.0f}' for y in grid['ylev']])
    ax.set_xlabel(r'Major allocation $x=s/s_{\mathrm{cap}}$', fontsize=sp.FS_LAB)
    ax.set_ylabel(sp.LAB['mm'][0], fontsize=sp.FS_LAB)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    grid = json.loads(args.metadata.read_text())['grids']
    sp.ps.apply()
    with np.load(args.data) as data:
        for mode in ('ms', 'sm'):
            c = data[f'major_x_c__mean_{mode}']
            mm = data[f'major_x_mm__mean_{mode}']
            hc = data[f'major_x_c__ci95_{mode}']
            hmm = data[f'major_x_mm__ci95_{mode}']
            norm = Normalize(-max(np.nanmax(abs(c)), np.nanmax(abs(mm))),
                             max(np.nanmax(abs(c)), np.nanmax(abs(mm))))
            fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8),
                                     layout='constrained',
                                     gridspec_kw={'width_ratios': [1, 1.25]})
            coverage_panel(axes[0], grid['major_x_c'], data['major_x_c__context'], c, hc, norm)
            im = financial_panel(axes[1], grid['major_x_mm'], mm, hmm, norm)
            for ax in axes:
                ax.grid(False)
                ax.tick_params(labelsize=sp.FS_TICK)
                sp._spines(ax)
            bar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
            bar.set_label(r'$\Delta_A$ (USD/tCO$_2$)', fontsize=sp.FS_LAB)
            bar.ax.tick_params(labelsize=sp.FS_TICK)
            ps.save(fig, str(args.out / f'price_distortion_replacement_mixed_{mode}'), check=False)
            plt.close(fig)


if __name__ == '__main__':
    main()
