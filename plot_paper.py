"""Paper figures over seeds (CPU only): reads results_majmin/seed*/ and writes results_majmin/figs/.

Exploitability (scenarios differ across seeds, so no pairing):
  convergence_weighted_job1        per-seed weighted exploitability over k (thin) and the mean over seeds
  boxplot_weighted_{job1,job2}     per lever level, the box is over seeds of the per-seed mean, red dot = mean
  job3_lp_exploit                  same for job 3: price distance to the LP (top), exact exploitability (bottom)
Market statistics (the common-noise bank is the same in every seed: market m is paired across seeds),
two aggregation orders, suffixes:
  _ms   markets then seeds: per-seed statistic over the markets, then mean over seeds, +- 95% CI over seeds (t)
  _sm   seeds then markets: per-market mean over seeds, then the statistic over the markets, +- 95% CI over markets
  heatmap_<metric>_job1_{ms,sm}, major_price_distortion_{x,s}_{ms,sm}, price_paths_{ref,c50}_job1_{ms,sm}

  python3 plot_paper.py --root results_majmin [--seeds 1 2 3 4 42]
"""
import os
import glob
import json
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='results_majmin')
ap.add_argument('--seeds', type=int, nargs='*', default=None)
ap.add_argument('--out', default=None, help='default: <root>/figs')
args = ap.parse_args()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import paper_style as ps
import seed_plots as sp
import seed_grids as sg

OUT = args.out or os.path.join(args.root, 'figs')
os.makedirs(OUT, exist_ok=True)
if args.seeds:
    SEEDS = [os.path.join(args.root, f'seed{s}') for s in args.seeds]
else:
    SEEDS = sorted(glob.glob(os.path.join(args.root, 'seed*')), key=lambda d: int(d.split('seed')[-1]))
NAMES = [os.path.basename(d) for d in SEEDS]
print(f'paper figures over {NAMES} -> {OUT}', flush=True)
summary = {'seeds': NAMES}
VIOLET, DEEP, LIGHT = '#8900e1', '#3f0068', '#c99cf0'
PRICE = dict(fill='#9dbbff', edge='#002680', dot='#0a5cff')
EXPL = dict(fill=LIGHT, edge=DEEP, dot=VIOLET)
FS_LAB, FS_TICK = sp.FS_LAB, sp.FS_TICK


def style(ax):
    ax.set_facecolor('white')
    ax.grid(True, color=sp.GRID, lw=0.7); ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, colors=sp.INK, pad=2)


def have(*parts):
    return [d for d in SEEDS if os.path.exists(os.path.join(d, *parts))]


def tci(Y):
    """mean and t-based 95% half-width over axis 0 (seeds)."""
    n = Y.shape[0]
    h = stats.t.ppf(0.975, n - 1) * Y.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(Y.shape[1:])
    return Y.mean(0), h


# ── convergence over k (job 1) ───────────────────────────────────────────────
def weighted_curve(run):
    prog = json.load(open(os.path.join(run, 'progress.json')))
    w = np.asarray(prog.get('type_shares', [0.4, 0.2, 0.4]), float)
    recs = [r for r in prog['records'] if 'prior' in r.get('blocks', {})]
    k = np.array([r['iteration'] for r in recs])
    gaps = np.array([[t['gap_relative'] for t in r['blocks']['prior']['per_type']] for r in recs])
    return k, 100 * (np.maximum(gaps, 0) @ w)


ds = have('job1', 'progress.json')
if ds:
    ps.apply()
    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor='white'); style(ax)
    curves = [weighted_curve(os.path.join(d, 'job1')) for d in ds]
    L = min(len(k) for k, _ in curves)
    for k, E in curves:
        ax.plot(k, E, color=LIGHT, lw=1.0)
    Em = np.mean([E[:L] for _, E in curves], 0)
    ax.plot(curves[0][0][:L], Em, color=VIOLET, lw=2.2, marker='o', ms=4, mec=DEEP, mew=0.6)
    ax.set_yscale('log')
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    allE = np.concatenate([E for _, E in curves]); lo, hi = max(allE.min(), 1e-2) / 1.3, allE.max() * 1.3
    ax.yaxis.set_major_locator(FixedLocator([v for v in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= v <= hi]))
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_ylim(lo, hi)
    ax.set_xlabel('Fictitious-play iteration $k$', fontsize=FS_LAB, labelpad=1)
    ax.set_ylabel('Weighted exploitability (%)', fontsize=FS_LAB, labelpad=2)
    fig.tight_layout(pad=0.3); ps.save(fig, os.path.join(OUT, 'convergence_weighted_job1'), check=False); plt.close(fig)
    summary['convergence_job1_last'] = {n: float(E[-1]) for n, (_, E) in zip([os.path.basename(d) for d in ds], curves)}


# ── boxplots over seeds of the per-level means ───────────────────────────────
XLAB = {'c': ('Coverage ratio $c$ (%)', 100.0), 's': ("Major's share $s$ (%)", 100.0),
        'Afloor': ('Price floor (USD/tCO$_2$)', 1.0), 'mm_share': ('Financial institutions (%)', 100.0),
        'kappa': (r'Penalty multiplier $\kappa^2$', 1.0)}
COORDS = ['c', 's', 'Afloor', 'mm_share', 'kappa']


def level_means(y, lev_idx, G, axes):
    """{axis: (levels, per-level mean of y)} for one seed."""
    out = {}
    for c_, nm in enumerate(axes):
        L = int(lev_idx[:, c_].max()) + 1
        col = COORDS.index(nm)
        levels = [float(np.median(G[lev_idx[:, c_] == l, col])) for l in range(L)]
        out[nm] = (levels, np.array([y[lev_idx[:, c_] == l].mean() for l in range(L)]))
    return out


def box_rows(rows, path, xlab):
    """rows: [(ylabel, colours, {axis: (levels, Y (n_seeds, L))})]."""
    ps.apply()
    axes = list(rows[0][2].keys())
    fig, axs = plt.subplots(len(rows), len(axes), figsize=(3.0 * len(axes) + 0.6, 3.6 * len(rows) + 0.3),
                            sharey='row', sharex='col', facecolor='white', squeeze=False)
    jit = np.random.default_rng(1)
    for r, (ylab, col, D) in enumerate(rows):
        for c_, nm in enumerate(axes):
            ax = axs[r, c_]; style(ax)
            levels, Y = D[nm]
            L = len(levels)
            ax.boxplot([Y[:, l] for l in range(L)], positions=np.arange(L), widths=0.55, showfliers=False,
                       patch_artist=True, boxprops=dict(facecolor=col['fill'], alpha=0.45, edgecolor=col['edge'], lw=1.0),
                       medianprops=dict(color=col['edge'], lw=1.6), whiskerprops=dict(color=col['edge'], lw=1.0),
                       capprops=dict(color=col['edge'], lw=1.0))
            for l in range(L):
                ax.scatter(l + jit.uniform(-0.15, 0.15, Y.shape[0]), Y[:, l], s=16, color=col['dot'], zorder=3, lw=0)
            ax.scatter(np.arange(L), Y.mean(0), s=46, color='red', zorder=5, lw=0)
            xl, sc = xlab[nm]
            ax.set_xticks(np.arange(L)); ax.set_xticklabels([f'{sc * v:.3g}' for v in levels])
            if r == len(rows) - 1:
                ax.set_xlabel(xl, fontsize=FS_LAB, labelpad=2)
            if c_ == 0:
                ax.set_ylabel(ylab, fontsize=FS_LAB, labelpad=3)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.8)
    ps.save(fig, path, check=False); plt.close(fig)


for job in ('job1', 'job2'):
    ds = have('data', f'audit_{job}', 'exploitability_profiles.npz')
    if not ds:
        continue
    per = []
    for d in ds:
        z = np.load(os.path.join(d, 'data', f'audit_{job}', 'exploitability_profiles.npz'))
        per.append(level_means(100 * np.asarray(z['wrel']), z['lev_idx'], z['G'], [str(a) for a in z['axes']]))
    D = {nm: (per[0][nm][0], np.stack([p[nm][1] for p in per])) for nm in per[0]}
    box_rows([('Weighted\nexploitability (%)', EXPL, D)], os.path.join(OUT, f'boxplot_weighted_{job}'), XLAB)
    summary[f'exploit_{job}'] = {os.path.basename(d): float(np.mean(p[list(p)[0]][1])) for d, p in zip(ds, per)}

ds = [d for d in have('data', 'job3_exact_drop100', 'exploitability_profiles.npz')
      if os.path.exists(os.path.join(d, 'data', 'job3_lp_drop100', 'lp_compare.json'))]
if ds:
    XL3 = {'c': XLAB['c'], 'mm_share': XLAB['mm_share'], 'kappa': (r'Fine $\kappa^1$ (USD/tCO$_2$)', 1.0)}
    pe, pp = [], []
    for d in ds:
        z = np.load(os.path.join(d, 'data', 'job3_exact_drop100', 'exploitability_profiles.npz'))
        lp = json.load(open(os.path.join(d, 'data', 'job3_lp_drop100', 'lp_compare.json')))
        axes = [str(a) for a in z['axes']]
        pe.append(level_means(100 * np.asarray(z['wrel']), z['lev_idx'], z['G'], axes))
        pp.append(level_means(100 * np.array([p['price'] for p in lp['profiles']]), z['lev_idx'], z['G'], axes))
    stack = lambda per: {nm: (per[0][nm][0], np.stack([p[nm][1] for p in per])) for nm in per[0]}
    box_rows([('Price distance\nto LP (%)', PRICE, stack(pp)), ('Weighted\nexploitability (%)', EXPL, stack(pe))],
             os.path.join(OUT, 'job3_lp_exploit'), XL3)


# ── market statistics: two aggregation orders ────────────────────────────────
def banks(job, group):
    ds = have('data', f'bank_{job}_{group}.npz')
    return ds, [sp.load_bank(os.path.join(d, 'data'), job, group) for d in ds]


ds, B = banks('job1', 'heat')
if ds:
    meta = B[0][1]['grids']
    for met, xa, ya in sg.HEATMAPS:
        lab, sc = sp.HEAT_LABEL[met]
        X = sc * np.stack([z[f'heat_{met}__{met}'] for z, _ in B]).astype(float)      # (n_seeds, ny, nx, S)
        m_ms, h_ms = tci(X.mean(-1))                                                   # markets, then seeds
        Xs = X.mean(0)                                                                 # seeds, then markets
        m_sm, h_sm = Xs.mean(-1), 1.96 * Xs.std(-1, ddof=1) / np.sqrt(Xs.shape[-1])
        for suf, m, h in (('ms', m_ms, h_ms), ('sm', m_sm, h_sm)):
            sp.heatmap(m, meta[f'heat_{met}'], lab, os.path.join(OUT, f'heatmap_{met}_job1_{suf}'), half=h)

for axis in ('x', 's'):
    d1, B1 = banks('job1', f'major_{axis}')
    d2, B2 = banks('job2', f'major_{axis}')
    ds = [d for d in d1 if d in d2]
    if not ds:
        continue
    B1 = [b for d, b in zip(d1, B1) if d in ds]; B2 = [b for d, b in zip(d2, B2) if d in ds]
    res = {'ms': [], 'sm': []}
    for ya in ('c', 'mm'):
        nm = f'major_{axis}_{ya}'
        A1 = np.stack([z[f'{nm}__price'] for z, _ in B1]).astype(float)             # (n_seeds, ny, nx, S)
        A2 = np.stack([z[f'{nm}__price'] for z, _ in B2]).astype(float)
        meta = B1[0][1]['grids'][nm]
        base = dict(xlev=meta['xlev'], ylev=meta['ylev'], ya=ya, xeq1=sp.xeq1_positions(meta, axis, meta['s_cap_rows']))
        D_seed = 100 * (A1 - A2).mean(-1) / A2.mean(-1)                                # per-seed Delta_A
        Dm, Dh = tci(D_seed)
        res['ms'].append(dict(base, D=Dm, H=Dh))
        a1, a2 = A1.mean(0), A2.mean(0)                                                # per-market seed means
        d = a1 - a2
        res['sm'].append(dict(base, D=100 * d.mean(-1) / a2.mean(-1),
                              H=100 * 1.96 * d.std(-1, ddof=1) / np.sqrt(d.shape[-1]) / a2.mean(-1)))
    for suf in ('ms', 'sm'):
        sp.major_distortion(res[suf], axis, os.path.join(OUT, f'major_price_distortion_{axis}_{suf}'))
        summary[f'major_{axis}_{suf}'] = [float(np.nanmin(p['D'])) for p in res[suf]] + [float(np.nanmax(p['D'])) for p in res[suf]]

ds, B = banks('job1', 'paths')
if ds:
    for nm, c in sg.PATHS:
        A = np.stack([z[f'paths_{nm}__A_daily'][0, 0] for z, _ in B]).astype(float)   # (n_seeds, S, T-1)
        sh = 100 * np.stack([z[f'paths_{nm}__short'][0, 0] for z, _ in B]).astype(float)
        # markets then seeds: per-seed mean / quantile paths averaged over seeds; sample paths pooled over seeds
        rng = np.random.default_rng(0)
        pool = rng.choice(A.shape[0] * A.shape[1], min(1000, A.shape[0] * A.shape[1]), replace=False)
        sp.price_paths(A.reshape(-1, A.shape[-1])[pool], sh.reshape(-1)[pool], sg.REF['Afloor'],
                       os.path.join(OUT, f'price_paths_{nm}_job1_ms'), mean=A.mean((0, 1)),
                       p10=np.quantile(A, 0.1, 1).mean(0), p90=np.quantile(A, 0.9, 1).mean(0))
        # seeds then markets: each market's price path averaged over seeds
        sp.price_paths(A.mean(0), sh.mean(0), sg.REF['Afloor'], os.path.join(OUT, f'price_paths_{nm}_job1_sm'))

with open(os.path.join(OUT, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
print(f'-> {OUT}')
