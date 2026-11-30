"""Job 3 (FP, no major, deterministic) against job 4 (the LP), scenario by scenario.

    python3 job3_lp_compare.py --run-dir results_majmin/job3_fine_ceil100_T100_K100_n50_seed42

FP side: the final mixture (slots 0..K, k = K + 1 components) in ONE deterministic market
per scenario with one particle per component and type (equal weights: no particle
error); per day the cleared price A_t, and per type the mean post-trade holdings and
the daily production per technology.
LP side: the planner's problem at the scenario's c (with the fine kappa1; per unit of mass
of private producers): the price lambda* (dual of the cap), the production schedule
q*_t (HiGHS primal), and the no-trade holdings path theta_t = theta_0 = cap (each private
producer starts with exactly its cap; market makers hold 0). Only the price, the
schedule and the terminal position are determined by the LP; the timing of trades is not.

Outputs (<run-dir>/lp_compare/):
  trajectories.pdf, traj_<i>.png   FP vs LP trajectories for --traj scenarios
  state_profiles.{pdf,png}         Latin-hypercube profiles over (c, mm_share, kappa1), one box per
                                   level, of relative RMS distances to the LP, in %:
      price     sqrt(mean_t (A_t - lambda*)^2) / lambda*
      holdings, production, weighted: D = sqrt(sum_j n_j mean_t ||X^FP_jt - X^LP_jt||^2)
                                         / (sum_j n_j mean_t ||X^LP_jt||)
        with X = theta (holdings), (cumulative fossil, cumulative gas) (production), or all three
  lp_compare.json                  every number above, per scenario
"""
import os
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--run-dir', required=True)
ap.add_argument('--traj', type=float, nargs='+',
                default=[0.30, 0.0, 70, 0.30, 0.5, 70, 0.645, 0.25, 70, 0.80, 0.0, 60, 0.95, 0.5, 80, 0.95, 0.0, 70],
                help='trajectory scenarios as triples c mm_share kappa1')
ap.add_argument('--n-levels', type=int, default=6)
ap.add_argument('--c-range', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                help='coverage-ratio range shown in the profiles (default: the training box)')
ap.add_argument('--mm-range', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                help='market-maker share range shown in the profiles (default: the training box)')
ap.add_argument('--out', default=None, help='default: <run-dir>/lp_compare')
ap.add_argument('--drop-first', type=int, default=0, help='leave slots 0..N-1 out of the mixture (tail averaging)')
ap.add_argument('--reps', type=int, default=5)
ap.add_argument('--design-seed', type=int, default=0)
ap.add_argument('--design', choices=['lhs', 'oat'], default='lhs', help='majmin_eval_common.profile_design')
args = ap.parse_args()

from majmin_eval_common import read_progress, set_env_from_progress
prog = read_progress(args.run_dir)
st = prog.get('setting') or {}
assert st.get('layout') == 'v5' and st.get('no_major') and st.get('deterministic') and st.get('penalty') == 'fixed', \
    'job 3 runs only (v5, no major, deterministic, fixed fine)'
set_env_from_progress(prog, prog['floor_max'])
os.environ['KETS_CLEAR_ITERS'] = str(prog.get('clear_iters', 40))

import json
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import linprog
import paper_style as ps
from envs.base_params import PRIVATE_GENERATOR
from envs.environment_majmin import MINORS, MAJOR
from utils_majmin import make_sim
from majmin_eval_common import make_env, load_mixture

T = int(prog['T_grid'][0])
env = make_env(T)
mix = load_mixture(args.run_dir, prog, args.drop_first)
k = mix['k']
sim = make_sim(env, mix['minor_static'], mix['maj_static'])
out_dir = args.out or os.path.join(args.run_dir, 'lp_compare')
os.makedirs(out_dir, exist_ok=True)
box = prog['gamma_box']
P = jnp.asarray(env.generate_P(jax.random.PRNGKey(0), T), jnp.float32)
Pn = np.asarray(P, np.float64)[:T]
_, ef, eg, cf, cg, _, capxi, _, _ = PRIVATE_GENERATOR
e, cost = np.array([ef, eg]), np.array([cf, cg])
zeros_n = jnp.zeros((k, T), jnp.float32)
print(f"job 3 vs LP | {args.run_dir} | K = {mix['K']} (k = {k} components from slot {args.drop_first}, one particle each) | box {box}", flush=True)


def gamma(c, mm, k1):
    return (float(c), 0.0, float(box['Afloor'][0]), float(mm), float(k1))


@jax.jit
def fp_markets(G):
    """Deterministic markets of the final mixture: A (N, T), holdings (N, T, 2), production (N, T, 2, 2)."""
    A, rho, H, _, ys, (Xf, _) = jax.vmap(lambda g: sim(mix['maj_buf'], mix['minor_buf'], jnp.int32(k), g, P,
                                                       jnp.zeros(T), jnp.zeros(T), (zeros_n, zeros_n), None, 0,
                                                       False))(G)
    return A[:, 1:], ys['theta_minor'], ys['q_minor'], Xf


def lp(c, k1):
    """Planner LP per unit of mass of private producers (with the fine): lambda, q (T, 2), profit."""
    obj = np.concatenate([-(Pn[:, None] - cost[None, :]).ravel(), [k1]])
    A_ = [np.concatenate([np.tile(e, T), [-1.0]])]; b_ = [c * T * capxi * e.max()]
    for t in range(T):
        r = np.zeros(2 * T + 1); r[2 * t:2 * t + 2] = 1.0; A_.append(r); b_.append(capxi)
    res = linprog(obj, A_ub=np.asarray(A_), b_ub=np.asarray(b_), bounds=[(0, None)] * (2 * T + 1), method='highs')
    assert res.status == 0
    return -float(res.ineqlin.marginals[0]), res.x[:2 * T].reshape(T, 2), -float(res.fun)


def compare(G):
    """FP and LP paths for scenarios G (list of gamma) and the distances."""
    A, th, q, Xf = fp_markets(jnp.asarray(G, jnp.float32))
    A, th, q = np.asarray(A, np.float64), np.asarray(th, np.float64), np.asarray(q, np.float64)
    out = []
    for i, g in enumerate(G):
        c, mm, k1 = g[0], g[3], g[4]
        lam, qlp, prof = lp(c, k1)
        w = np.array([0.8 - mm, mm])                          # private producers, market makers
        cap = c * T * capxi * e.max()
        fp = {'A': A[i], 'theta': th[i], 'cumq': np.cumsum(q[i], axis=0)}          # (T,), (T,2), (T,2,2)
        lpp = {'A': np.full(T, lam), 'theta': np.stack([np.full(T, cap), np.zeros(T)], 1),
               'cumq': np.stack([np.cumsum(qlp, axis=0), np.zeros((T, 2))], 1)}
        def dist(keys):
            num = den = 0.0
            for a in range(2):
                dsq = np.zeros(T); nrm = np.zeros(T)
                for kk in keys:
                    xf = fp[kk][:, a].reshape(T, -1); xl = lpp[kk][:, a].reshape(T, -1)
                    dsq += ((xf - xl) ** 2).sum(1); nrm += (xl ** 2).sum(1)
                num += w[a] * dsq.mean(); den += w[a] * np.sqrt(nrm).mean()
            return float(np.sqrt(num) / den)
        E_fp = float((np.asarray(Xf[0])[i][:, env.dic_indexes['xi']] @ e).mean())       # private producers' emissions
        th_T = float(np.asarray(Xf[0])[i][:, env.dic_indexes['theta']].mean())
        out.append({'gamma': list(g), 'lambda_lp': lam, 'A_fp_mean': float(A[i].mean()),
                    'price': float(np.sqrt(((A[i] - lam) ** 2).mean()) / lam),
                    'holdings': dist(['theta']), 'production': dist(['cumq']), 'weighted': dist(['theta', 'cumq']),
                    'fossil_days_fp': float(q[i][:, 0, 0].sum() / capxi), 'fossil_days_lp': float(qlp[:, 0].sum() / capxi),
                    'gas_fp': float(q[i][:, 0, 1].sum()), 'emissions_over_cap_fp': E_fp / cap,
                    'shortfall_private_fp': max(E_fp - th_T, 0.0), 'profit_lp': prof,
                    '_paths': (fp, lpp)})
    return out


# ── trajectories ─────────────────────────────────────────────────────────────
ps.apply()
trip = np.asarray(args.traj, float).reshape(-1, 3)
TR = compare([gamma(*r) for r in trip])
t = np.arange(T)
with PdfPages(os.path.join(out_dir, 'trajectories.pdf')) as pdf:
    for i, r in enumerate(TR):
        fp, lpp = r['_paths']
        g = r['gamma']
        fig, axs = plt.subplots(1, 4, figsize=(9.6, 2.3))
        axs[0].plot(t, fp['A'], color='k', lw=1.1, label='FP')
        axs[0].plot(t, lpp['A'], color='C3', ls='--', lw=1.1, label=r'LP $\lambda^\star$')
        axs[0].set_title('Price (USD/tCO$_2$)', fontsize=7)
        for a, (lab, col) in enumerate((('private', ps.TYPE_COLORS[0]), ('market makers', ps.TYPE_COLORS[2]))):
            if a == 0:
                for kk, (tech, ls) in enumerate((('fossil', '-'), ('gas', ':'))):
                    dq_fp = np.diff(np.concatenate([[0], fp['cumq'][:, a, kk]]))
                    dq_lp = np.diff(np.concatenate([[0], lpp['cumq'][:, a, kk]]))
                    axs[1].plot(t, dq_fp, color=col, ls=ls, lw=1.0, label=f'{tech} FP')
                    axs[1].plot(t, dq_lp, color='C3', ls=ls, lw=1.0, alpha=0.7, label=f'{tech} LP')
                axs[2].plot(t, fp['cumq'][:, a] @ e, color=col, lw=1.0, label='FP')
                axs[2].plot(t, lpp['cumq'][:, a] @ e, color='C3', ls='--', lw=1.0, label='LP')
            axs[3].plot(t, fp['theta'][:, a], color=col, lw=1.0, label=f'{lab} FP')
            axs[3].plot(t, lpp['theta'][:, a], color=col, ls='--', lw=0.9, alpha=0.7, label=f'{lab} LP (no trade)')
        axs[1].set_title('Daily production, private', fontsize=7)
        axs[2].set_title('Cumulative emissions, private', fontsize=7)
        axs[3].set_title('Holdings per unit of mass', fontsize=7)
        for ax in axs:
            ax.set_xlabel('Day $t$', fontsize=7); ax.tick_params(labelsize=6); ax.legend(fontsize=4.8, frameon=False)
        fig.suptitle(f"c = {g[0]:.3f}, market makers {100 * g[3]:.0f}%, $\\kappa^1$ = {g[4]:.0f}  |  "
                     f"price: FP {r['A_fp_mean']:.2f} vs LP {r['lambda_lp']:.2f}  |  fossil days FP {r['fossil_days_fp']:.1f} "
                     f"vs LP {r['fossil_days_lp']:.1f}  |  distance: price {100 * r['price']:.1f}%, weighted states "
                     f"{100 * r['weighted']:.1f}%", fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        pdf.savefig(fig)
        ps.save(fig, os.path.join(out_dir, f'traj_{i}'), check=False)
        print(f"  traj {i}: c {g[0]:.3f} mm {g[3]:.2f} k1 {g[4]:.0f} | price FP {r['A_fp_mean']:.2f} LP {r['lambda_lp']:.2f} | "
              f"fossil days FP {r['fossil_days_fp']:.1f} LP {r['fossil_days_lp']:.1f} | gas FP {r['gas_fp']:.1f} | "
              f"emissions/cap {r['emissions_over_cap_fp']:.3f} | distances price {100 * r['price']:.1f}% holdings "
              f"{100 * r['holdings']:.1f}% production {100 * r['production']:.1f}% weighted {100 * r['weighted']:.1f}%",
              flush=True)

# ── state-distance profiles over the box (Latin hypercube, as exploitability_profiles.py) ──
AXES = [('c', args.c_range or box['c']), ('mm_share', args.mm_range or box['mm_share']), ('kappa', box['kappa'])]
lev = [[round(float(x), 4) for x in np.linspace(lo, hi, args.n_levels)] for _, (lo, hi) in AXES]
from majmin_eval_common import profile_design
_G, lev_idx = profile_design([(a, l) for (a, _), l in zip(AXES, lev)], [a for a, _ in AXES], {}, args.reps,
                             args.design, args.design_seed, int(prog.get('seed', 0)))
N = len(_G)
G = [gamma(*row) for row in _G]
R = compare(G)
ROWS = [('price', 'Price', '0.25'), ('holdings', 'Holdings', ps.TYPE_COLORS[0]),
        ('production', 'Production', ps.TYPE_COLORS[2]), ('weighted', 'Weighted states', '0.25')]
LABEL = {'c': ('Coverage ratio $c$ (%)', 100.0), 'mm_share': (ps.AXIS_LABEL['financial_inst'], 100.0),
         'kappa': (r'Fine $\kappa^1$ (USD/tCO$_2$)', 1.0)}
fig, axs = plt.subplots(len(ROWS), len(AXES), figsize=(1.9 * len(AXES) + 0.8, 1.65 * len(ROWS)), sharey='row',
                        squeeze=False)
jit = np.random.default_rng(1)
for r_, (key, rlab, col) in enumerate(ROWS):
    y = np.array([100 * x[key] for x in R])
    for c_, (anm, _) in enumerate(AXES):
        ax = axs[r_][c_]
        data = [y[lev_idx[:, c_] == l] for l in range(args.n_levels)]
        ax.boxplot(data, positions=np.arange(args.n_levels), widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=col, alpha=0.18, edgecolor=col, lw=0.7), medianprops=dict(color=col, lw=1.0),
                   whiskerprops=dict(color=col, lw=0.7), capprops=dict(color=col, lw=0.7))
        inc = lev_idx[:, c_] >= 0
        ax.scatter(lev_idx[inc, c_] + jit.uniform(-0.15, 0.15, inc.sum()), y[inc], s=7, color=col, zorder=3, lw=0)
        ax.scatter(np.arange(args.n_levels), [d.mean() for d in data], s=16, color='red', zorder=5, lw=0)  # mean
        ax.axhline(0, color='0.5', ls='--', lw=0.7)
        xl, sc = LABEL[anm]
        ax.set_xticks(np.arange(args.n_levels)); ax.set_xticklabels([f'{sc * v:.3g}' for v in lev[c_]], fontsize=6)
        if r_ == len(ROWS) - 1:
            ax.set_xlabel(xl, fontsize=7)
        if c_ == 0:
            ax.set_ylabel(f'{rlab}\ndistance to LP (%)', fontsize=7)
        ax.tick_params(labelsize=6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
fig.tight_layout()
ps.save(fig, os.path.join(out_dir, 'state_profiles'), check=False)

strip = lambda L: [{k_: v for k_, v in x.items() if k_ != '_paths'} for x in L]
with open(os.path.join(out_dir, 'lp_compare.json'), 'w') as f:
    json.dump({'run': args.run_dir, 'K': mix['K'], 'trajectories': strip(TR), 'profiles': strip(R),
               'levels': {a: l for (a, _), l in zip(AXES, lev)}}, f, indent=1)
for key in ('price', 'holdings', 'production', 'weighted'):
    v = np.array([x[key] for x in R]) * 100
    print(f"{key:11s} distance over {N} scenarios: median {np.median(v):.2f}%, mean {v.mean():.2f}%, max {v.max():.2f}%",
          flush=True)
worst = sorted(R, key=lambda x: -x['weighted'])[:5]
print("largest weighted distances: " + "; ".join(
    f"c {x['gamma'][0]:.3f} mm {x['gamma'][3]:.2f} k1 {x['gamma'][4]:.0f}: {100 * x['weighted']:.1f}% "
    f"(price FP {x['A_fp_mean']:.1f} vs LP {x['lambda_lp']:.1f})" for x in worst), flush=True)
print(f"-> {out_dir}", flush=True)
