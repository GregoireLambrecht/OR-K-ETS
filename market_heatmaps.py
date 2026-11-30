"""Market outcomes of a finished major-minor run on 2-D lever grids (heatmaps).

The final mixture plays S markets per cell with COMMON noise (the same draws in every cell);
the levers not on the grid stay at gamma_ref. Metrics, mean over the S markets:
  vol       std over the year of the daily log-returns of the cleared price A_t   (c x mm_share)
  turnover  traded volume over the year / total allocation Theta_tot              (c x mm_share)
  floor     share of days with A_t at the floor                                   (c x Afloor)
  blocked   sum_t G_t on floor days / Theta_tot                                   (Afloor x mm_share)
  short     share of emitting firms short at year end (mass-weighted: private
            producers + the major)                                                (c x kappa)
  price     average cleared price over the year (days 1..T-1)                     (s x mm_share)
gamma_ref: c, Afloor, mm_share, kappa given; s = the "equal needs" share: the major gets the
share of Theta_tot equal to its share of full-capacity emissions, so both producer types
start with the same coverage (recomputed in every cell, since mm_share moves the masses).

  python3 market_heatmaps.py --run-dir results_majmin/<run> [--S 10]
"""
import os
import json
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--run-dir', required=True)
ap.add_argument('--S', type=int, default=10, help='common-noise markets per cell')
ap.add_argument('--ref', type=float, nargs=4, default=[0.8, 6.0, 0.2, 3.0], metavar=('C', 'AFLOOR', 'MM', 'KAPPA'))
ap.add_argument('--out', default=None, help='default: <run>/heatmaps')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--metrics', nargs='+', default=None, help='subset of vol turnover floor blocked short price')
args = ap.parse_args()

from majmin_eval_common import read_progress, set_env_from_progress, make_env, load_mixture
prog = read_progress(args.run_dir)
set_env_from_progress(prog, prog['floor_max'])
os.environ['KETS_CLEAR_ITERS'] = str(prog.get('clear_iters', 40))

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import paper_style as ps
from envs.environment_majmin import MINORS
from utils import VERIFY_SEED
from utils_majmin import make_sim, draw_markets, COMP_SEED

T, n = int(prog['T_grid'][0]), int(prog['n_sim'])
env = make_env(T).set_T(T)
mix = load_mixture(args.run_dir, prog)
k = mix['k']
sim = make_sim(env, mix['minor_static'], mix['maj_static'])
out_dir = args.out or os.path.join(args.run_dir, 'heatmaps')
os.makedirs(out_dir, exist_ok=True)
S = args.S

# common noise: one draw of S markets, reused in every cell (gamma replaced per cell)
dummy = lambda kk, b: jnp.zeros((b, 5), jnp.float32)
_, P, eps0, imaj, imin, _ = draw_markets(env, jax.random.fold_in(jax.random.PRNGKey(VERIFY_SEED), 900 + args.seed),
                                         S, T, n, dummy)
imin = tuple(x[0] for x in imin)
ck = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(COMP_SEED), k), S)
u = jnp.arange(S) % k
ap_ = np.asarray(env.agent_params)
full = T * ap_[:, 6] * np.maximum(ap_[:, 1], ap_[:, 2])          # full-capacity dirty emissions per unit of mass


def s_equal_needs(c, mm):
    w = np.asarray(env.bind(jnp.asarray([c, 0.5, 1.0, mm, 3.0], jnp.float32)).context_weights())
    return float(w[1] * full[1] / (w[0] * full[0] + w[1] * full[1]))


@jax.jit
def cell(g):
    """Metrics of the S markets at scenario g (5,)."""
    G5 = jnp.broadcast_to(g, (S, 5))
    A, rho, H, r0, ys, (Xf, X0f) = jax.vmap(lambda gg, p, e, im, c, uu: sim(
        mix['maj_buf'], mix['minor_buf'], jnp.int32(k), gg, p, e, im, imin, c, uu, False))(G5, P, eps0, imaj, ck, u)
    eg = env.bind(g)
    tot = eg.total_cap_v5()
    Ac = A[:, 1:]                                                   # (S, T) cleared prices
    lr = jnp.log(Ac[:, 1:] / Ac[:, :-1])
    vol = jnp.std(lr, axis=1)
    traded = jnp.sum(ys['rho'][..., 1] * ys['B'], axis=1)          # executed volume = rho_b * B
    fl = ys['on_floor'].astype(jnp.float32)
    blocked = jnp.sum(fl * ys['G'], axis=1)
    _, short_t = jax.vmap(lambda xf, x0: eg.minor_gaps(xf, x0))(Xf, X0f)    # (S, 3): priv, major, FI
    w = eg.context_weights()
    short = (w[0] * short_t[:, 0] + w[1] * short_t[:, 1]) / (w[0] + w[1])
    return dict(vol=vol, turnover=traded / tot, floor=fl.mean(axis=1), blocked=blocked / tot, short=short,
                price=Ac[:, 1:].mean(axis=1))


LEV = {'c': [0.35, 0.47, 0.59, 0.71, 0.83, 0.95], 'mm_share': [0.05, 0.13, 0.21, 0.29, 0.37, 0.45],
       'Afloor': [1.0, 3.6, 6.2, 8.8, 11.4, 14.0], 'kappa': [1.5, 2.3, 3.1, 3.9, 4.7, 5.5],
       's': [0.10, 0.26, 0.42, 0.58, 0.74, 0.90]}
LAB = {'c': ('Coverage ratio $c$ (%)', 100.0), 'mm_share': ('Financial institutions (%)', 100.0),
       'Afloor': ('Price floor (USD/tCO$_2$)', 1.0), 'kappa': (r'Penalty multiplier $\kappa^2$', 1.0),
       's': ("Major's share $s$ (%)", 100.0)}
# (metric, x lever, y lever, colorbar label, scale to %)
PLOTS = [('vol', 'c', 'mm_share', 'Std of daily log-returns (%)', 100.0),
         ('turnover', 'c', 'mm_share', 'Turnover (% of allocation)', 100.0),
         ('floor', 'c', 'Afloor', 'Days at the floor (%)', 100.0),
         ('blocked', 'Afloor', 'mm_share', 'Blocked volume (% of allocation)', 100.0),
         ('short', 'c', 'kappa', 'Firms short (%)', 100.0),
         ('price', 's', 'mm_share', 'Average price (USD/tCO$_2$)', 1.0)]
if args.metrics:
    PLOTS = [p for p in PLOTS if p[0] in args.metrics]
c0, af0, mm0, k0 = args.ref
print(f"market heatmaps | {args.run_dir} | mixture k={k} | S={S} common-noise markets per cell | "
      f"gamma_ref c={c0} Afloor={af0} mm={mm0} kappa={k0}, s = equal needs "
      f"({s_equal_needs(c0, mm0):.3f} at the ref)", flush=True)

BLUE = LinearSegmentedColormap.from_list('nyu_blue', [(0.0, '#edf2ff'), (0.35, '#9dbbff'), (0.7, '#0a5cff'), (1.0, '#002680')])
FS_LAB, FS_TICK = 17, 13
ps.apply()
res = {}
for met, xa, ya, clab, sc in PLOTS:
    Z = np.zeros((len(LEV[ya]), len(LEV[xa])))
    for iy, vy in enumerate(LEV[ya]):
        for ix, vx in enumerate(LEV[xa]):
            p = dict(c=c0, Afloor=af0, mm_share=mm0, kappa=k0)
            p[xa], p[ya] = vx, vy
            s = p['s'] if 's' in p else s_equal_needs(p['c'], p['mm_share'])
            g = jnp.asarray([p['c'], s, p['Afloor'], p['mm_share'], p['kappa']], jnp.float32)
            Z[iy, ix] = float(np.mean(np.asarray(cell(g)[met]))) * sc
    res[met] = dict(x=xa, y=ya, xlev=LEV[xa], ylev=LEV[ya], Z=Z.tolist())
    print(f"  {met:9s} ({xa} x {ya}): min {Z.min():.2f}  max {Z.max():.2f}  mean {Z.mean():.2f}", flush=True)

    fig, ax = plt.subplots(figsize=(6.2, 5.0), facecolor='white')
    im = ax.imshow(Z, origin='lower', cmap=BLUE, aspect='auto')
    vmid = 0.5 * (Z.min() + Z.max())
    for iy in range(Z.shape[0]):
        for ix in range(Z.shape[1]):
            ax.text(ix, iy, f'{Z[iy, ix]:.2g}' if abs(Z[iy, ix]) < 10 else f'{Z[iy, ix]:.0f}', ha='center',
                    va='center', fontsize=11, color='white' if Z[iy, ix] > vmid else '#1f1f1e')
    xl, xs = LAB[xa]; yl, ys_ = LAB[ya]
    ax.set_xticks(range(len(LEV[xa]))); ax.set_xticklabels([f'{xs * v:.3g}' for v in LEV[xa]])
    ax.set_yticks(range(len(LEV[ya]))); ax.set_yticklabels([f'{ys_ * v:.3g}' for v in LEV[ya]])
    ax.set_xlabel(xl, fontsize=FS_LAB, labelpad=2); ax.set_ylabel(yl, fontsize=FS_LAB, labelpad=2)
    ax.tick_params(labelsize=FS_TICK, pad=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(clab, fontsize=FS_LAB, labelpad=4); cb.ax.tick_params(labelsize=FS_TICK)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    ps.save(fig, os.path.join(out_dir, f'heatmap_{met}'))
with open(os.path.join(out_dir, 'heatmaps.json'), 'w') as f:
    json.dump({'run': args.run_dir, 'S': S, 'gamma_ref': dict(c=c0, Afloor=af0, mm_share=mm0, kappa=k0,
               s='equal needs'), 'metrics': res}, f, indent=1)
print(f"-> {out_dir}", flush=True)
