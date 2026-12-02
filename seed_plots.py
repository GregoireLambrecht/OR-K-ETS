"""Paper-style figures drawn from the market-bank data (plot_seed.py: one seed; plot_paper.py: over seeds).
White background, no titles, large tight labels, NYU colours (blue = prices, violet = exploitability)."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import paper_style as ps

FS_LAB, FS_TICK = 17, 13
INK, GRID = '#1f1f1e', '#e6e5e1'
BLUE = LinearSegmentedColormap.from_list('nyu_blue', [(0.0, '#edf2ff'), (0.35, '#9dbbff'), (0.7, '#0a5cff'), (1.0, '#002680')])
DIV = LinearSegmentedColormap.from_list('nyu_div', ['#002680', '#0a5cff', '#e8e7e3', '#8900e1', '#3f0068'])
BR = LinearSegmentedColormap.from_list('blue_red', ['#0a5cff', '#c9c9c9', '#e0181b'])
LAB = {'c': ('Coverage ratio $c$ (%)', 100.0), 'mm': ('Financial institutions (%)', 100.0),
       'Afloor': ('Price floor (USD/tCO$_2$)', 1.0), 'kappa': (r'Penalty multiplier $\kappa^2$', 1.0),
       's': ("Major's share $s$ (%)", 100.0), 'x': (r'Major allocation $x = s / s_{\mathrm{cap}}$', 1.0)}
HEAT_LABEL = {'vol': ('Std of daily log-returns (%)', 100.0), 'turnover': ('Turnover (% of allocation)', 100.0),
              'floor': ('Days at the floor (%)', 100.0), 'blocked': ('Blocked volume (% of allocation)', 100.0),
              'short': ('Firms short (%)', 100.0), 'price': ('Average price (USD/tCO$_2$)', 1.0)}


def _spines(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def heatmap(Z, meta, clab, path, half=None):
    """Z (ny, nx) already scaled; half: optional +- 95% CI half-widths written under the values."""
    ps.apply()
    fig, ax = plt.subplots(figsize=(6.2, 5.0), facecolor='white')
    im = ax.imshow(Z, origin='lower', cmap=BLUE, aspect='auto')
    ax.grid(False)
    vmid = 0.5 * (np.nanmin(Z) + np.nanmax(Z))
    for iy in range(Z.shape[0]):
        for ix in range(Z.shape[1]):
            v = Z[iy, ix]
            col = 'white' if v > vmid else INK
            txt = f'{v:.2g}' if abs(v) < 10 else f'{v:.0f}'
            if half is None:
                ax.text(ix, iy, txt, ha='center', va='center', fontsize=11, color=col)
            else:
                ax.text(ix, iy + 0.13, txt, ha='center', va='center', fontsize=11, color=col)
                ax.text(ix, iy - 0.22, f'±{half[iy, ix]:.2g}', ha='center', va='center', fontsize=8, color=col)
    xl, xs = LAB[meta['xa']]; yl, ys_ = LAB[meta['ya']]
    ax.set_xticks(range(len(meta['xlev']))); ax.set_xticklabels([f'{xs * v:.3g}' for v in meta['xlev']])
    ax.set_yticks(range(len(meta['ylev']))); ax.set_yticklabels([f'{ys_ * v:.3g}' for v in meta['ylev']])
    ax.set_xlabel(xl, fontsize=FS_LAB, labelpad=2); ax.set_ylabel(yl, fontsize=FS_LAB, labelpad=2)
    ax.tick_params(labelsize=FS_TICK, pad=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(clab, fontsize=FS_LAB, labelpad=4); cb.ax.tick_params(labelsize=FS_TICK)
    _spines(ax)
    fig.tight_layout(pad=0.3)
    ps.save(fig, path, check=False)
    plt.close(fig)


def major_distortion(panels, axis, path):
    """panels: [dict(D, H (ny, nx) in %, xlev, ylev, ya, xeq1 per row (position of x = 1 or NaN))]."""
    ps.apply()
    vmax = max(np.nanmax(np.abs(p['D'])) for p in panels)
    NCS = [len(p['xlev']) for p in panels]
    FV, FH = (11, 8) if max(NCS) <= 8 else (8.5, 6.5)
    fig, axs = plt.subplots(1, len(panels), figsize=(0.62 * sum(NCS) + 3.5, 5.2), facecolor='white',
                            layout='constrained', gridspec_kw={'width_ratios': NCS})
    for ax, P_ in zip(np.atleast_1d(axs), panels):
        D, Hh = P_['D'], P_['H']
        im = ax.imshow(D, origin='lower', cmap=DIV, vmin=-vmax, vmax=vmax, aspect='auto', zorder=1)
        ax.grid(False)
        for iy in range(D.shape[0]):
            for ix in range(D.shape[1]):
                if not np.isfinite(D[iy, ix]):            # s > 1: not feasible
                    ax.add_patch(plt.Rectangle((ix - 0.5, iy - 0.5), 1, 1, facecolor='white', edgecolor='#8a8a8a',
                                               hatch='///', lw=0, zorder=2))
                    continue
                strong = abs(D[iy, ix]) > 0.55 * vmax
                ax.text(ix, iy + 0.12, f'{D[iy, ix]:+.1f}', zorder=4, ha='center', va='center', fontsize=FV,
                        color='white' if strong else INK,
                        fontweight='bold' if abs(D[iy, ix]) > Hh[iy, ix] else 'normal')
                ax.text(ix, iy - 0.22, f'±{Hh[iy, ix]:.1f}', zorder=4, ha='center', va='center', fontsize=FH,
                        color='white' if strong else '#6b6a66')
        for yy, x_ in enumerate(P_['xeq1']):            # x = 1 (equal needs): column outline or a line per row
            if not np.isfinite(x_):
                continue
            for xv in ((x_ - 0.5, x_ + 0.5) if abs(x_ - round(x_)) < 1e-6 else (x_,)):
                ax.plot([xv, xv], [yy - 0.5, yy + 0.5], color=INK, ls='--', lw=1.4, zorder=3)
        xl_, xsc = LAB[axis]; yl, ysc = LAB[P_['ya']]
        ax.set_xticks(range(len(P_['xlev']))); ax.set_xticklabels([f'{xsc * v:.3g}' for v in P_['xlev']])
        ax.set_yticks(range(len(P_['ylev']))); ax.set_yticklabels([f'{ysc * v:.3g}' for v in P_['ylev']])
        ax.set_xlabel(xl_, fontsize=FS_LAB, labelpad=2); ax.set_ylabel(yl, fontsize=FS_LAB, labelpad=2)
        ax.tick_params(labelsize=FS_TICK, pad=2)
        _spines(ax)
    cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.01)
    cb.set_label(r'$\Delta_A$ (%)', fontsize=FS_LAB, labelpad=4); cb.ax.tick_params(labelsize=FS_TICK)
    ps.save(fig, path, check=False)
    plt.close(fig)


def price_paths(A, short, floor, path, n_paths=1000, mean=None, p10=None, p90=None):
    """A (S, T-1) daily cleared prices (days 1..T-1), short (S,) in %, floor: the price floor.
    mean / p10 / p90 default to the statistics of A."""
    ps.apply()
    S, Tm = A.shape
    t = np.arange(1, Tm + 1)
    mean = A.mean(0) if mean is None else mean
    p10 = np.quantile(A, 0.1, 0) if p10 is None else p10
    p90 = np.quantile(A, 0.9, 0) if p90 is None else p90
    fig, ax = plt.subplots(figsize=(8.0, 4.8), facecolor='white')
    norm = Normalize(vmin=np.quantile(short, 0.02), vmax=np.quantile(short, 0.98))
    rng = np.random.default_rng(1)
    idx = rng.choice(S, min(n_paths, S), replace=False)
    idx = idx[np.argsort(np.abs(short[idx] - np.median(short)))]   # extremes drawn last, on top
    for i in idx:
        ax.plot(t, A[i], color=BR(norm(short[i])), lw=0.45, alpha=0.35, zorder=1)
    ax.plot(t, p10, color='black', ls='--', lw=1.4, zorder=3, label='10% and 90% quantiles')
    ax.plot(t, p90, color='black', ls='--', lw=1.4, zorder=3)
    ax.plot(t, mean, color='black', lw=2.4, zorder=3, label='Mean')
    sm = plt.cm.ScalarMappable(cmap=BR, norm=norm)
    cb = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label('Firms short at year end (%)', fontsize=FS_LAB - 2, labelpad=4); cb.ax.tick_params(labelsize=FS_TICK)
    cb.solids.set_alpha(1.0)
    ax.axhline(floor, color='#6b6a66', ls=':', lw=1.6, zorder=3, label='Price floor')
    ax.set_xlabel('Day $t$', fontsize=FS_LAB, labelpad=1)
    ax.set_ylabel(r'Allowance price $A_t$ (USD/tCO$_2$)', fontsize=FS_LAB, labelpad=2)
    ax.set_xlim(1, Tm); ax.set_ylim(bottom=0)
    ax.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
    _spines(ax)
    ax.tick_params(labelsize=FS_TICK, pad=2)
    ax.legend(fontsize=FS_TICK, frameon=False, loc='upper left', ncol=3)
    fig.tight_layout(pad=0.3)
    ps.save(fig, path, check=False)
    plt.close(fig)


def xeq1_positions(meta, axis, s_caps):
    """Per row: where x = 1 sits on the horizontal axis (s_caps: s_cap per row)."""
    xl = np.asarray(meta['xlev'])
    vals = [1.0] * len(meta['ylev']) if axis == 'x' else s_caps
    return [float(np.interp(v, xl, np.arange(len(xl)), left=np.nan, right=np.nan)) for v in vals]


def load_bank(data_dir, job, group):
    import json
    z = np.load(os.path.join(data_dir, f'bank_{job}_{group}.npz'))
    meta = json.load(open(os.path.join(data_dir, f'bank_{job}_{group}.json')))
    return z, meta
