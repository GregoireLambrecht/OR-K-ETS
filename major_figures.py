"""The two figures on the major: strategic (job 1) vs price-taking (job 2) major.

Both runs are played with the LAST --last best responses (default 50) and the SAME randomness:
common noise, particle noise and component draws (stratified; market m plays major
component m mod k). The two runs share the environment setting (only the major's training
differs), so they are simulated in one process.

Reference scenario: c = 0.8, Afloor = 6, kappa = 3, mm_share = 0.2, x = 1, where the major's
share is s = x * s_cap(mm) and s_cap is the "equal needs" share (the major's share of
full-capacity emissions: both producer types start at the same coverage).
Days 1..T-1 everywhere (day 0 follows the clearing convention).

Figure 1 (fig_major_price_distortion): Delta_A = [mean_{t,m} (A1 - A2)] / [mean_{t,m} A2] (%),
  per cell, 95% interval from the per-market paired differences (clustered by market).
  (a) c x x, (b) mm_share x x (c = 0.8), the other levers at the reference.
Figure 2 (fig_major_orders): the major's order f0 / C^{f,0} at a typical state, as a function
  of its holdings X = theta0 / N0, at t = T/4, T/2, 3T/4: mean over components, 10-90% band.
  Typical state: means over --S-state markets of job 1 (pre-trade major state of day t: its
  history xi, eps, and the public A_{t-1}, A_avg, P, H); the order is evaluated at a = the
  mean cleared A_t. N0 = E[e . xi_T + eps_T] of the job-2 major over --S-state markets.

  python3 major_figures.py --job1 results_majmin/<job1> --job2 results_majmin/<job2> [--S 100 --S-state 1000]
"""
import os
import json
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--job1', required=True)
ap.add_argument('--job2', required=True)
ap.add_argument('--last', type=int, default=0, help='mixture of the last N best responses; 0 = the full mixture')
ap.add_argument('--S', type=int, default=100, help='paired markets per heatmap cell')
ap.add_argument('--S-state', type=int, default=1000, help='markets for the typical state and N0')
ap.add_argument('--out', default=None, help='default: <job1>/major_figs')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--axis', choices=['x', 's'], default='x',
                help="figure 1's horizontal lever: x = s / s_cap (default) or the major's share s itself")
ap.add_argument('--levels', type=float, nargs='+', default=None, help='levels of that lever')
ap.add_argument('--fig1-only', action='store_true')
args = ap.parse_args()

from majmin_eval_common import read_progress, set_env_from_progress, make_env, load_mixture
p1, p2 = read_progress(args.job1), read_progress(args.job2)
for key in ('setting', 'T_grid', 'n_sim', 'gamma_box', 'clear_iters'):
    assert p1.get(key) == p2.get(key), f'the two runs differ in {key}'
set_env_from_progress(p1, p1['floor_max'])
os.environ['KETS_CLEAR_ITERS'] = str(p1.get('clear_iters', 40))

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import paper_style as ps
from envs.environment_majmin import MAJOR, _order
from utils import VERIFY_SEED, norm_gamma, _atomic_json
from utils_majmin import make_sim, draw_markets, COMP_SEED

T, n = int(p1['T_grid'][0]), int(p1['n_sim'])
env = make_env(T).set_T(T)
IDX = env.dic_indexes
out_dir = args.out or os.path.join(args.job1, 'major_figs')
os.makedirs(out_dir, exist_ok=True)


def last_mix(run, prog):
    K = len(prog['records'])
    return load_mixture(run, prog, drop_first=(K + 1 - args.last) if args.last > 0 else 0)


MIX = [last_mix(args.job1, p1), last_mix(args.job2, p2)]
KS = [m['k'] for m in MIX]                    # components per job (the full mixtures differ in size)
SIM = [make_sim(env, m['minor_static'], m['maj_static']) for m in MIX]
MIXNAME = f'last {args.last} BR' if args.last > 0 else 'full mixture'
print(f"major figures | job1 {args.job1} (k={KS[0]}) | job2 {args.job2} (k={KS[1]}) | {MIXNAME} each | "
      f"S={args.S} paired markets per cell, S_state={args.S_state}", flush=True)

ap_ = np.asarray(env.agent_params)
full = T * ap_[:, 6] * np.maximum(ap_[:, 1], ap_[:, 2])


def s_cap(mm):
    w = np.asarray(env.bind(jnp.asarray([0.8, 0.5, 6.0, mm, 3.0], jnp.float32)).context_weights())
    return float(w[1] * full[1] / (w[0] * full[0] + w[1] * full[1]))


REF = dict(c=0.8, Afloor=6.0, kappa=3.0, mm=0.2, x=1.0)


def gamma(c=REF['c'], Afloor=REF['Afloor'], kappa=REF['kappa'], mm=REF['mm'], x=REF['x'], s=None):
    return jnp.asarray([c, x * s_cap(mm) if s is None else s, Afloor, mm, kappa], jnp.float32)


def markets(S, salt):
    dummy = lambda kk, b: jnp.zeros((b, 5), jnp.float32)
    _, P, eps0, imaj, imin, _ = draw_markets(env, jax.random.fold_in(jax.random.PRNGKey(VERIFY_SEED), salt), S, T, n, dummy)
    # one component key per market, shared by both jobs (the stratified draw then uses each job's own k);
    # the major of market m plays component m mod k_j
    ck = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(COMP_SEED), 7), S)
    return dict(P=P, eps0=eps0, imaj=imaj, imin=tuple(x[0] for x in imin), ck=ck)


def run(j, g, mk):
    """Job j (0 or 1) on S markets at scenario g, the same randomness for both jobs."""
    m, sim = MIX[j], SIM[j]
    S_ = mk['P'].shape[0]
    G = jnp.broadcast_to(g, (S_, 5))
    u = jnp.arange(S_) % KS[j]
    return jax.vmap(lambda gg, p, e, im, c, uu: sim(m['maj_buf'], m['minor_buf'], jnp.int32(KS[j]), gg, p, e, im,
                                                    mk['imin'], c, uu, False))(G, mk['P'], mk['eps0'], mk['imaj'],
                                                                               mk['ck'], u)


run_A = [jax.jit(lambda g, mk, j=j: run(j, g, mk)[0]) for j in range(2)]

# ── Figure 1: price distortion ───────────────────────────────────────────────
mk1 = markets(args.S, 1000 + args.seed)
AX = args.axis
LEV = {'c': [0.35, 0.47, 0.59, 0.71, 0.83, 0.95], 'mm': [0.05, 0.13, 0.21, 0.29, 0.37, 0.45],
       AX: args.levels or ([round(0.1 * i, 2) for i in range(16)] if AX == 'x' else [0.25, 0.40, 0.55, 0.70, 0.85, 1.00])}


def x_levels(ya):
    """Horizontal levels of a panel. In the coverage panel (mm fixed at the reference) x stops at its
    maximum x_max = 1 / s_cap(mm) (s = 1), added as the last column; the mm panel keeps the full grid and
    shades the cells with s > 1."""
    lev = list(LEV[AX])
    if AX == 'x' and ya == 'c':
        xmax = 1.0 / s_cap(REF['mm'])
        lev = [v for v in lev if v <= xmax + 1e-6]
        if lev[-1] < xmax - 1e-3:
            lev.append(float(xmax))                 # exact (s = 1); the tick label rounds it
    return lev


def delta(g):
    A1 = np.asarray(run_A[0](g, mk1))[:, 2:]          # cleared prices of days 1..T-1
    A2 = np.asarray(run_A[1](g, mk1))[:, 2:]
    den = A2.mean()
    d_m = (A1 - A2).mean(axis=1)                      # per-market paired difference
    sd = 100 * d_m.std(ddof=1) / den                  # std across markets of the relative paired difference
    return 100 * d_m.mean() / den, 1.96 * sd / np.sqrt(len(d_m)), sd, A1.mean(), A2.mean()


panels = {}
for pan, ya in (('a', 'c'), ('b', 'mm')):
    XL = x_levels(ya)
    D = np.zeros((len(LEV[ya]), len(XL))); H = np.zeros_like(D); SD = np.zeros_like(D)
    M1 = np.zeros_like(D); M2 = np.zeros_like(D)
    for iy, vy in enumerate(LEV[ya]):
        for ix, vx in enumerate(XL):
            g = gamma(**{ya: vy, AX: vx})
            if float(g[1]) > 1.0 + 1e-6:                  # s = x s_cap > 1: the major would hold more than the cap
                D[iy, ix] = H[iy, ix] = SD[iy, ix] = M1[iy, ix] = M2[iy, ix] = np.nan
                continue
            D[iy, ix], H[iy, ix], SD[iy, ix], M1[iy, ix], M2[iy, ix] = delta(g)
    # where x = 1 sits on the horizontal axis, per row (s_cap depends on mm)
    xcap = [float(np.interp(1.0 if AX == 'x' else s_cap(vy if ya == 'mm' else REF['mm']), XL,
                            np.arange(len(XL)), left=np.nan, right=np.nan)) for vy in LEV[ya]]
    panels[pan] = dict(y=ya, ylev=LEV[ya], xlev=XL, axis=AX, delta=D.tolist(), half=H.tolist(), std=SD.tolist(),
                       A_job1=M1.tolist(), A_job2=M2.tolist(), x_eq_1_position=xcap)
    sig = np.abs(D) > H
    ok = np.isfinite(D)
    print(f"  fig 1 ({pan}) {ya} x {AX}: Delta_A min {np.nanmin(D):+.2f} max {np.nanmax(D):+.2f} %, "
          f"{int(sig[ok].sum())}/{int(ok.sum())} cells with 0 outside the 95% interval ({int((~ok).sum())} cells "
          f"with s > 1 not computed); mean price job 2 {np.nanmin(M2):.1f}..{np.nanmax(M2):.1f}", flush=True)

ps.apply()
DIV = LinearSegmentedColormap.from_list('nyu_div', ['#002680', '#0a5cff', '#e8e7e3', '#8900e1', '#3f0068'])
FS_LAB, FS_TICK = 17, 13
LAB = {'c': ('Coverage ratio $c$ (%)', 100.0), 'mm': ('Financial institutions (%)', 100.0),
       'x': (r'Major allocation $x = s / s_{\mathrm{cap}}$', 1.0), 's': (r"Major's share $s$ (%)", 100.0)}
vmax = max(np.nanmax(np.abs(np.asarray(panels[p]['delta'], float))) for p in panels)
NCS = [len(panels[p]['xlev']) for p in ('a', 'b')]
FV, FH = (11, 8) if max(NCS) <= 8 else (8.5, 6.5)       # cell text sizes
fig, axs = plt.subplots(1, 2, figsize=(0.62 * sum(NCS) + 3.5, 5.2), facecolor='white', layout='constrained',
                        gridspec_kw={'width_ratios': NCS})
for ax, pan in zip(axs, ('a', 'b')):
    P_ = panels[pan]; D = np.asarray(P_['delta'], float); Hh = np.asarray(P_['half'], float); SDd = np.asarray(P_['std'], float)
    im = ax.imshow(D, origin='lower', cmap=DIV, vmin=-vmax, vmax=vmax, aspect='auto', zorder=1)
    for iy in range(D.shape[0]):
        for ix in range(D.shape[1]):
            if not np.isfinite(D[iy, ix]):            # s > 1: not feasible, shaded
                ax.add_patch(plt.Rectangle((ix - 0.5, iy - 0.5), 1, 1, facecolor='white', edgecolor='#8a8a8a',
                                           hatch='///', lw=0, zorder=2))
                continue
            strong = abs(D[iy, ix]) > 0.55 * vmax
            ax.text(ix, iy + 0.12, f'{D[iy, ix]:+.1f}', zorder=4, ha='center', va='center', fontsize=FV,
                    color='white' if strong else '#1f1f1e', fontweight='bold' if abs(D[iy, ix]) > Hh[iy, ix] else 'normal')
            ax.text(ix, iy - 0.22, f'±{Hh[iy, ix]:.1f}', zorder=4, ha='center', va='center', fontsize=FH,
                    color='white' if strong else '#6b6a66')
    xc = np.asarray(P_['x_eq_1_position'])
    if np.isfinite(xc).any():                         # x = 1 (equal needs), per row
        for yy, x_ in enumerate(xc):                  # on a grid column: outline it; between columns: a line
            if not np.isfinite(x_):
                continue
            xs_ = (x_ - 0.5, x_ + 0.5) if abs(x_ - round(x_)) < 1e-6 else (x_,)
            for xv in xs_:
                ax.plot([xv, xv], [yy - 0.5, yy + 0.5], color='#1f1f1e', ls='--', lw=1.4, zorder=3)
    xl_, xsc = LAB[AX]
    ax.set_xticks(range(len(P_['xlev']))); ax.set_xticklabels([f'{xsc * v:.3g}' for v in P_['xlev']])
    yl, ysc = LAB[P_['y']]
    ax.set_yticks(range(6)); ax.set_yticklabels([f'{ysc * v:.3g}' for v in P_['ylev']])
    ax.set_xlabel(xl_, fontsize=FS_LAB, labelpad=2); ax.set_ylabel(yl, fontsize=FS_LAB, labelpad=2)
    ax.tick_params(labelsize=FS_TICK, pad=2)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.01)
cb.set_label(r'$\Delta_A$ (%)', fontsize=FS_LAB, labelpad=4); cb.ax.tick_params(labelsize=FS_TICK)
ps.save(fig, os.path.join(out_dir, f'fig_major_price_distortion_{AX}'), check=False)
if args.fig1_only:
    _atomic_json(os.path.join(out_dir, f'major_fig1_{AX}.json'), {
        'job1': args.job1, 'job2': args.job2, 'mixture': MIXNAME, 'k': KS, 'S': args.S, 'reference': dict(REF, s=s_cap(REF['mm'])),
        'fig1': panels})
    raise SystemExit(0)

# ── Figure 2: the major's orders at the same state ───────────────────────────
g_ref = gamma()
eg = env.bind(g_ref)
ctx = norm_gamma(g_ref)
mk2 = markets(args.S_state, 2000 + args.seed)
A1, _, _, _, ys1, (Xf1, X0f1) = jax.jit(lambda g: run(0, g, mk2))(g_ref)
_, _, _, _, _, (_, X0f2) = jax.jit(lambda g: run(1, g, mk2))(g_ref)
X0f2 = np.asarray(X0f2)
N0 = float(np.mean(np.sum(X0f2[:, IDX['xi']] * X0f2[:, IDX['e']], axis=-1) + X0f2[:, IDX['eps']]))
A1 = np.asarray(A1); X0d = np.asarray(ys1['X0']); Hd = np.asarray(ys1['H']); thm = np.asarray(ys1['theta_minor'])
TS = [int(round(T / 4)), int(round(T / 2)), int(round(3 * T / 4))]
XG = np.round(np.arange(0.50, 1.3001, 0.05), 2)
print(f"  fig 2: N0 (job-2 major's need, {args.S_state} markets) = {N0:.1f} | days {TS}", flush=True)

sc = eg.A_scale
state_info, curves = {}, {}
for t in TS:
    xbar = X0d[:, t].mean(axis=0)                     # pre-trade major state of day t (mean over markets)
    hbar = Hd[:, t].mean(axis=0)
    a_t = float(A1[:, t + 1].mean())                  # mean cleared price of day t
    th_rel = X0d[:, t, IDX['theta']] / N0
    state_info[t] = dict(A_t=a_t, A_pre=float(xbar[IDX['A']]), A_avg=float(xbar[IDX['A_avg']]), P=float(xbar[IDX['P']]),
                         xi=[float(v) for v in xbar[IDX['xi']]], eps=float(xbar[IDX['eps']]),
                         theta_over_N0_quantiles={q: float(np.quantile(th_rel, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                         theta_priv_mean=float(thm[:, t, 0].mean()), theta_fi_mean=float(thm[:, t, 1].mean()),
                         cap_f=float(xbar[IDX['cap_f']]))
    Xs = np.repeat(xbar[None], len(XG), axis=0)
    Xs[:, IDX['theta']] = XG * N0
    Xs = jnp.asarray(Xs, jnp.float32)
    curves[t] = {}
    for j, lab in ((0, 'strategic'), (1, 'price taker')):
        rows = []
        for comp in MIX[j]['nets']:
            net = comp[MAJOR]

            def order(x):
                out = net(env.net_input(x, jnp.asarray(hbar, jnp.float32)), ctx)
                p, _, _ = eg.sched(x, out)
                return _order(jnp.float32(a_t), p, sc) / x[IDX['cap_f']]
            rows.append(np.asarray(jax.vmap(order)(Xs)))
        R = np.stack(rows)                            # (components, len(XG))
        curves[t][lab] = dict(mean=R.mean(0).tolist(), p10=np.quantile(R, 0.1, 0).tolist(),
                              p90=np.quantile(R, 0.9, 0).tolist())
    q = state_info[t]['theta_over_N0_quantiles']
    print(f"  t={t}: A_t {a_t:.1f}, A_pre {state_info[t]['A_pre']:.1f}, A_avg {state_info[t]['A_avg']:.1f}, "
          f"theta0/N0 p10-p90 {q[0.1]:.2f}-{q[0.9]:.2f} (median {q[0.5]:.2f}) | f/C at X=1: strategic "
          f"{np.interp(1.0, XG, curves[t]['strategic']['mean']):+.3f}, price taker "
          f"{np.interp(1.0, XG, curves[t]['price taker']['mean']):+.3f}", flush=True)

COL = {'strategic': ('#009b8a', 'Strategic'), 'price taker': ('#fb0f78', 'Price taker')}
fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.6), sharey=True, facecolor='white')
for ax, t in zip(axs, TS):
    for lab in ('strategic', 'price taker'):
        c, name = COL[lab]; cu = curves[t][lab]
        ax.fill_between(100 * XG, cu['p10'], cu['p90'], color=c, alpha=0.18, lw=0)
        ax.plot(100 * XG, cu['mean'], color=c, lw=2.0, label=name)
    q = state_info[t]['theta_over_N0_quantiles']
    ax.axvspan(100 * q[0.1], 100 * q[0.9], color='#e8e7e3', alpha=0.6, lw=0, zorder=0)
    ax.axvline(100, color='#8a8a8a', ls='--', lw=1.0); ax.axhline(0, color='#1f1f1e', lw=0.9)
    ax.set_xlabel(r'Holdings $X = \theta^0 / N^0$ (%)', fontsize=FS_LAB, labelpad=1)
    ax.text(0.03, 0.04, f'$t = {t}$', transform=ax.transAxes, fontsize=FS_LAB - 2)
    ax.grid(True, color='#e6e5e1', lw=0.7); ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, pad=2)
axs[0].set_ylabel(r'Order $f^0 / C^{f,0}$', fontsize=FS_LAB, labelpad=2)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, fontsize=FS_LAB - 2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.92))
ps.save(fig, os.path.join(out_dir, 'fig_major_orders'), check=False)

_atomic_json(os.path.join(out_dir, 'major_figures.json'), {
    'job1': args.job1, 'job2': args.job2, 'mixture': MIXNAME, 'k': KS, 'S': args.S, 'S_state': args.S_state,
    'reference': dict(REF, s=s_cap(REF['mm'])), 'fig1': panels, 'N0': N0, 'days': TS, 'X': XG.tolist(),
    'state': {str(t): v for t, v in state_info.items()}, 'fig2': {str(t): v for t, v in curves.items()}})
print(f"-> {out_dir}", flush=True)
