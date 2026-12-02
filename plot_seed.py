"""Validated per-seed figures from results_majmin/seed<N>/data (CPU only, no simulation).

  heatmap_<metric>_<job>          market heatmaps (job 1 and job 2), +- 95% CI over the markets
  major_price_distortion_{x,s}    Delta_A = mean(A1 - A2) / mean(A2), +- 95% CI clustered by market
  price_paths_{ref,c50}_<job>     1000 sample paths coloured by the share of firms short, mean, 10-90%

  python3 plot_seed.py --seed-dir results_majmin/seed42
"""
import os
import json
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--seed-dir', required=True)
args = ap.parse_args()

import seed_plots as sp
import seed_grids as sg

DATA, FIGS = os.path.join(args.seed_dir, 'data'), os.path.join(args.seed_dir, 'figs')
os.makedirs(FIGS, exist_ok=True)
summary = {}


def ci(X):
    """mean and 95% half-width over the last axis (markets)."""
    n = np.sum(np.isfinite(X), -1)
    return np.nanmean(X, -1), 1.96 * np.nanstd(X, -1, ddof=1) / np.sqrt(np.maximum(n, 1))


# ── market heatmaps ───────────────────────────────────────────────────────────
for job in ('job1', 'job2'):
    if not os.path.exists(os.path.join(DATA, f'bank_{job}_heat.npz')):
        continue
    z, meta = sp.load_bank(DATA, job, 'heat')
    for met, xa, ya in sg.HEATMAPS:
        lab, sc = sp.HEAT_LABEL[met]
        m, h = ci(z[f'heat_{met}__{met}'])
        sp.heatmap(sc * m, meta['grids'][f'heat_{met}'], lab, os.path.join(FIGS, f'heatmap_{met}_{job}'), half=sc * h)
        summary[f'heatmap_{met}_{job}'] = [float(np.nanmin(sc * m)), float(np.nanmax(sc * m))]

# ── major: price distortion (job 1 vs job 2, paired markets) ─────────────────
for axis in ('x', 's'):
    f1, f2 = (os.path.join(DATA, f'bank_{j}_major_{axis}.npz') for j in ('job1', 'job2'))
    if not (os.path.exists(f1) and os.path.exists(f2)):
        continue
    (z1, m1), (z2, _) = sp.load_bank(DATA, 'job1', f'major_{axis}'), sp.load_bank(DATA, 'job2', f'major_{axis}')
    panels = []
    for ya in ('c', 'mm'):
        nm = f'major_{axis}_{ya}'
        A1, A2 = z1[f'{nm}__price'].astype(float), z2[f'{nm}__price'].astype(float)   # (ny, nx, S)
        den = A2.mean(-1)
        d = A1 - A2
        D = 100 * d.mean(-1) / den
        H = 100 * 1.96 * d.std(-1, ddof=1) / np.sqrt(d.shape[-1]) / den
        meta = m1['grids'][nm]
        panels.append(dict(D=D, H=H, xlev=meta['xlev'], ylev=meta['ylev'], ya=ya,
                           xeq1=sp.xeq1_positions(meta, axis, meta['s_cap_rows'])))
        summary[f'major_{axis}_{ya}'] = dict(min=float(np.nanmin(D)), max=float(np.nanmax(D)),
                                            significant=int(np.nansum(np.abs(D) > H)), cells=int(np.isfinite(D).sum()))
    sp.major_distortion(panels, axis, os.path.join(FIGS, f'major_price_distortion_{axis}'))

# ── price paths ───────────────────────────────────────────────────────────────
for job in ('job1', 'job2'):
    if not os.path.exists(os.path.join(DATA, f'bank_{job}_paths.npz')):
        continue
    z, meta = sp.load_bank(DATA, job, 'paths')
    for nm, c in sg.PATHS:
        A = z[f'paths_{nm}__A_daily'][0, 0].astype(float)
        short = 100 * z[f'paths_{nm}__short'][0, 0].astype(float)
        sp.price_paths(A, short, sg.REF['Afloor'], os.path.join(FIGS, f'price_paths_{nm}_{job}'))
        summary[f'price_paths_{nm}_{job}'] = dict(mean=float(A.mean()), floor=float(z[f'paths_{nm}__floor'][0, 0].mean()),
                                                 short=float(short.mean()),
                                                 corr=float(np.corrcoef(short, A.mean(1))[0, 1]))

with open(os.path.join(FIGS, 'summary_bank_figs.json'), 'w') as f:
    json.dump(summary, f, indent=1)
for k, v in summary.items():
    print(f'  {k}: {v}')
print(f'-> {FIGS}')
