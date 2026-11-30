"""Job 3 paper figure: price distance to the LP (top) and exact weighted exploitability
(bottom), one column per lever, boxes over the scenarios with the mean as a red dot.
Reads the saved outputs of job3_lp_compare.py and job3_exact_exploitability.py (same design).

  python3 job3_lp_figure.py --lp <dir with lp_compare.json> --exact <dir with exploitability_profiles.npz> --out <base>
"""
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import paper_style as ps

ap = argparse.ArgumentParser()
ap.add_argument('--lp', required=True)
ap.add_argument('--exact', required=True)
ap.add_argument('--out', required=True, help='output path without extension')
args = ap.parse_args()

# NYU palette (NYU_COLORS.md): blues for prices, violets for exploitability
PRICE = dict(fill='#9dbbff', edge='#002680', dot='#0a5cff')
EXPL = dict(fill='#c99cf0', edge='#3f0068', dot='#8900e1')
MEAN, INK, GRID = 'red', '#1f1f1e', '#e6e5e1'

ps.apply()
lp = json.load(open(f'{args.lp}/lp_compare.json'))
z = np.load(f'{args.exact}/exploitability_profiles.npz')
G, lev_idx = z['G'], z['lev_idx']
axes = [str(a) for a in z['axes']]
assert axes == ['c', 'mm_share', 'kappa'], axes
# the two runs must hold the same scenarios, in the same order
g_lp = np.array([p['gamma'] for p in lp['profiles']], float)
assert g_lp.shape[0] == G.shape[0] and np.allclose(g_lp[:, [0, 3, 4]], G[:, [0, 3, 4]], atol=1e-4), 'designs differ'

price = 100 * np.array([p['price'] for p in lp['profiles']])
expl = 100 * np.asarray(z['wrel'])
levels = [lp['levels'][a] for a in axes]
XLAB = {'c': ('Coverage ratio $c$ (%)', 100.0), 'mm_share': ('Financial institutions (%)', 100.0),
        'kappa': (r'Fine $\kappa^1$ (USD/tCO$_2$)', 1.0)}
ROWS = [(price, 'Price distance\nto LP (%)', PRICE), (expl, 'Weighted\nexploitability (%)', EXPL)]
FS_LAB, FS_TICK = 17, 13

fig, axs = plt.subplots(2, 3, figsize=(13.0, 6.6), sharey='row', sharex='col', facecolor='white')
jit = np.random.default_rng(1)
for r, (y, ylab, col) in enumerate(ROWS):
    for c, nm in enumerate(axes):
        ax = axs[r, c]
        ax.set_facecolor('white')
        L = len(levels[c])
        inc = lev_idx[:, c] >= 0
        data = [y[lev_idx[:, c] == l] for l in range(L)]
        ax.boxplot(data, positions=np.arange(L), widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=col['fill'], alpha=0.45, edgecolor=col['edge'], lw=1.0),
                   medianprops=dict(color=col['edge'], lw=1.6), whiskerprops=dict(color=col['edge'], lw=1.0),
                   capprops=dict(color=col['edge'], lw=1.0))
        ax.scatter(lev_idx[inc, c] + jit.uniform(-0.15, 0.15, inc.sum()), y[inc], s=16, color=col['dot'],
                   zorder=3, lw=0, alpha=0.85)
        ax.scatter(np.arange(L), [d.mean() for d in data], s=46, color=MEAN, zorder=5, lw=0)
        ax.axhline(0, color='#8a8a8a', ls='--', lw=0.8)
        ax.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(INK)
        ax.tick_params(labelsize=FS_TICK, colors=INK, pad=2)
        xl, sc = XLAB[nm]
        ax.set_xticks(np.arange(L)); ax.set_xticklabels([f'{sc * v:.3g}' for v in levels[c]])
        if r == 1:
            ax.set_xlabel(xl, fontsize=FS_LAB, labelpad=2, color=INK)
        if c == 0:
            ax.set_ylabel(ylab, fontsize=FS_LAB, labelpad=3, color=INK)
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.8)
ps.save(fig, args.out)
for nm, y in (('price', price), ('exploitability', expl)):
    print(f"{nm}: mean {y.mean():.2f} %, median {np.median(y):.2f} %, max {y.max():.2f} %")
