"""Cleared price paths A_t at one scenario (default: the major figures' reference
c = 0.8, Afloor = 6, kappa = 3, mm_share = 0.2, s = s_cap(0.2), the equal-needs share).
Mean (black) and 10-90% band over --S markets, plus --n-paths sample paths coloured by the market's
share of emitting firms short at year end (mass-weighted: private producers + the major), from
blue (few short) to red (many short). Days 1..T-1.

  python3 price_paths.py --run-dir results_majmin/<run> [--last 50] [--S 1024]
"""
import os
import json
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--run-dir', required=True)
ap.add_argument('--last', type=int, default=0, help='mixture of the last N best responses (0 = full mixture)')
ap.add_argument('--S', type=int, default=1024)
ap.add_argument('--n-paths', type=int, default=1000)
ap.add_argument('--ref', type=float, nargs=4, default=[0.8, 6.0, 0.2, 3.0], metavar=('C', 'AFLOOR', 'MM', 'KAPPA'))
ap.add_argument('--out', default=None, help='default: <run>/paper_figs')
ap.add_argument('--seed', type=int, default=0)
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
import paper_style as ps
from utils import VERIFY_SEED
from utils_majmin import make_sim, draw_markets, COMP_SEED

T, n = int(prog['T_grid'][0]), int(prog['n_sim'])
env = make_env(T).set_T(T)
K = len(prog['records'])
mix = load_mixture(args.run_dir, prog, drop_first=(K + 1 - args.last) if args.last > 0 else 0)
k = mix['k']
sim = make_sim(env, mix['minor_static'], mix['maj_static'])
out_dir = args.out or os.path.join(args.run_dir, 'paper_figs')
os.makedirs(out_dir, exist_ok=True)

c0, af0, mm0, k0 = args.ref
ap_ = np.asarray(env.agent_params)
full = T * ap_[:, 6] * np.maximum(ap_[:, 1], ap_[:, 2])
w = np.asarray(env.bind(jnp.asarray([c0, 0.5, af0, mm0, k0], jnp.float32)).context_weights())
s0 = float(w[1] * full[1] / (w[0] * full[0] + w[1] * full[1]))
g = jnp.asarray([c0, s0, af0, mm0, k0], jnp.float32)

S = args.S
dummy = lambda kk, b: jnp.zeros((b, 5), jnp.float32)
_, P, eps0, imaj, imin, _ = draw_markets(env, jax.random.fold_in(jax.random.PRNGKey(VERIFY_SEED), 3000 + args.seed),
                                         S, T, n, dummy)
imin = tuple(x[0] for x in imin)
ck = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(COMP_SEED), k), S)
u = jnp.arange(S) % k
A, rho, H, r0, ys, (Xf, X0f) = jax.jit(lambda gg: jax.vmap(lambda p, e, im, c, uu: sim(
    mix['maj_buf'], mix['minor_buf'], jnp.int32(k), gg, p, e, im, imin, c, uu, False))(P, eps0, imaj, ck, u))(g)
A = np.asarray(A)[:, 2:]                              # cleared prices of days 1..T-1
eg = env.bind(g)
_, short_t = jax.vmap(lambda xf, x0: eg.minor_gaps(xf, x0))(Xf, X0f)          # (S, 3): priv, major, FI
short_t = np.asarray(short_t)
short = 100 * (w[0] * short_t[:, 0] + w[1] * short_t[:, 1]) / (w[0] + w[1])   # % of emitters short
fl = np.asarray(ys['on_floor'])[:, 1:]
t = np.arange(1, T)
mean, p10, p90 = A.mean(0), np.quantile(A, 0.1, 0), np.quantile(A, 0.9, 0)
mixname = (f'last{args.last}' if args.last > 0 else 'full') + ('' if abs(c0 - 0.8) < 1e-9 else f'_c{int(round(100 * c0))}')
print(f"price paths | {args.run_dir} | mixture {mixname} (k={k}) | S={S} | c={c0} s={s0:.3f} Afloor={af0} mm={mm0} "
      f"kappa={k0} | mean price {A.mean():.2f}, day-1 {mean[0]:.2f}, day T-1 {mean[-1]:.2f}, 10-90% at T/2 "
      f"{p10[T // 2 - 1]:.1f}-{p90[T // 2 - 1]:.1f}, days at the floor {100 * fl.mean():.1f} %, firms short "
      f"{short.mean():.1f} % (p10-p90 {np.quantile(short, 0.1):.0f}-{np.quantile(short, 0.9):.0f} %), "
      f"corr(short, mean price) {np.corrcoef(short, A.mean(1))[0, 1]:+.2f}", flush=True)

ps.apply()
FS_LAB, FS_TICK = 17, 13
fig, ax = plt.subplots(figsize=(8.0, 4.8), facecolor='white')
ax.set_facecolor('white')
from matplotlib.colors import LinearSegmentedColormap, Normalize
BR = LinearSegmentedColormap.from_list('blue_red', ['#0a5cff', '#c9c9c9', '#e0181b'])
norm = Normalize(vmin=np.quantile(short, 0.02), vmax=np.quantile(short, 0.98))
rng = np.random.default_rng(1)
idx = rng.choice(S, min(args.n_paths, S), replace=False)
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
ax.axhline(af0, color='#6b6a66', ls=':', lw=1.6, zorder=3, label='Price floor')
ax.set_xlabel('Day $t$', fontsize=FS_LAB, labelpad=1)
ax.set_ylabel(r'Allowance price $A_t$ (USD/tCO$_2$)', fontsize=FS_LAB, labelpad=2)
ax.set_xlim(1, T - 1); ax.set_ylim(bottom=0)
ax.grid(True, color='#e6e5e1', lw=0.7); ax.set_axisbelow(True)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.tick_params(labelsize=FS_TICK, pad=2)
ax.legend(fontsize=FS_TICK, frameon=False, loc='upper left', ncol=3)
fig.tight_layout(pad=0.3)
ps.save(fig, os.path.join(out_dir, f'price_paths_ref_{mixname}'))
with open(os.path.join(out_dir, f'price_paths_ref_{mixname}.json'), 'w') as f:
    json.dump({'run': args.run_dir, 'mixture': mixname, 'S': S, 'gamma': [float(x) for x in g],
               'mean': mean.tolist(), 'p10': p10.tolist(), 'p90': p90.tolist(),
               'floor_share': float(fl.mean()), 'short_mean': float(short.mean())}, f)
