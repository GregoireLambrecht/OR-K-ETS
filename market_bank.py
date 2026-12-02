"""Raw market data of one finished run (job 1 or job 2) on the common-noise bank (seed_grids.py).

The run's FULL mixture plays the same S markets in every cell of the group's grids. Saved per cell
and per market (days 1..T-1), so that any statistic can be aggregated later in either order
(markets then seeds, or seeds then markets):
  price     mean cleared price A_t
  vol       std of the daily log-returns of A_t
  turnover  traded volume sum_t rho_b B_t / Theta_tot
  floor     share of days with A_t at the floor
  blocked   sum_t G_t on floor days / Theta_tot
  short     share of emitting firms short at year end (mass-weighted private producers + the major)
  short_priv, short_major, short_fi   per type
Group 'paths' also saves the daily A_t and floor flags (S, T-1).

  python3 market_bank.py --run-dir results_majmin/seed42/job1 --group heat --out results_majmin/seed42/data
"""
import os
import json
import time
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--run-dir', required=True)
ap.add_argument('--group', required=True, choices=['heat', 'major_x', 'major_s', 'paths'])
ap.add_argument('--S', type=int, default=1024)
ap.add_argument('--out', required=True)
ap.add_argument('--major-sales', action='store_true',
                help='replay x >= 1 on the major_x grids and save executed trade and payoff metrics')
args = ap.parse_args()
if args.major_sales and args.group != 'major_x':
    ap.error('--major-sales requires --group major_x')

from majmin_eval_common import read_progress, set_env_from_progress, make_env, load_mixture
prog = read_progress(args.run_dir)
set_env_from_progress(prog, prog['floor_max'])
os.environ['KETS_CLEAR_ITERS'] = str(prog.get('clear_iters', 40))

import numpy as np
import jax
import jax.numpy as jnp
from utils import VERIFY_SEED
from utils_majmin import make_sim, draw_markets, COMP_SEED
import seed_grids as sg

t0 = time.time()
T, n = int(prog['T_grid'][0]), int(prog['n_sim'])
env = make_env(T).set_T(T)
mix = load_mixture(args.run_dir, prog)
k = mix['k']
sim = make_sim(env, mix['minor_static'], mix['maj_static'])
S = args.S
job = os.path.basename(os.path.normpath(args.run_dir))
os.makedirs(args.out, exist_ok=True)

dummy = lambda kk, b: jnp.zeros((b, 5), jnp.float32)
_, P, eps0, imaj, imin, _ = draw_markets(env, jax.random.fold_in(jax.random.PRNGKey(VERIFY_SEED), sg.BANK_SALT),
                                         S, T, n, dummy)
imin = tuple(x[0] for x in imin)
ck = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(COMP_SEED), sg.COMP_SALT), S)
u = jnp.arange(S) % k
DAILY = args.group == 'paths'
MET = ['price', 'vol', 'turnover', 'floor', 'blocked', 'short', 'short_priv', 'short_major', 'short_fi']


if args.major_sales:
    MET += ['sold', 'bought', 'sale_revenue', 'purchase_cost', 'payoff', 'initial_allowances']


@jax.jit
def cell(g):
    G5 = jnp.broadcast_to(g, (S, 5))
    A, rho, H, r0, ys, (Xf, X0f) = jax.vmap(lambda gg, p, e, im, c, uu: sim(
        mix['maj_buf'], mix['minor_buf'], jnp.int32(k), gg, p, e, im, imin, c, uu, False))(G5, P, eps0, imaj, ck, u)
    eg = env.bind(g)
    tot = eg.total_cap_v5()
    Ad = A[:, 2:]                                                    # days 1..T-1
    lr = jnp.log(Ad[:, 1:] / Ad[:, :-1])
    fl = ys['on_floor'][:, 1:].astype(jnp.float32)
    traded = jnp.sum(ys['rho'][:, 1:, 1] * ys['B'][:, 1:], axis=1)
    blocked = jnp.sum(fl * ys['G'][:, 1:], axis=1)
    _, sh = jax.vmap(lambda xf, x0: eg.minor_gaps(xf, x0))(Xf, X0f)   # (S, 3): priv, major, FI
    w = eg.context_weights()
    out = dict(price=Ad.mean(1), vol=jnp.std(lr, axis=1), turnover=traded / tot, floor=fl.mean(1),
               blocked=blocked / tot, short=(w[0] * sh[:, 0] + w[1] * sh[:, 1]) / (w[0] + w[1]),
               short_priv=sh[:, 0], short_major=sh[:, 1], short_fi=sh[:, 2])
    if args.major_sales:
        sales = jnp.maximum(-ys['f0'][:, 1:], 0.0)
        purchases = jnp.maximum(ys['f0'][:, 1:], 0.0)
        out.update(sold=sales.sum(1), bought=purchases.sum(1), sale_revenue=(Ad * sales).sum(1),
                   purchase_cost=(Ad * purchases).sum(1), payoff=r0,
                   initial_allowances=jnp.broadcast_to(g[1] * tot, (S,)))
    if DAILY:
        out['A_daily'] = Ad
        out['floor_daily'] = fl
    return out


GR = sg.grids(env, T, args.group)
save, meta = {}, {}
for name, gd in GR.items():
    G = gd['G']
    ny, nx = G.shape[:2]
    res = {m: np.full((ny, nx, S), np.nan, np.float32) for m in MET}
    if DAILY:
        res['A_daily'] = np.full((ny, nx, S, T - 1), np.nan, np.float32)
        res['floor_daily'] = np.full((ny, nx, S, T - 1), np.nan, np.float16)
    for iy in range(ny):
        for ix in range(nx):
            if (args.major_sales and gd['xlev'][ix] < 1) or not np.isfinite(G[iy, ix]).all():
                continue
            o = cell(jnp.asarray(G[iy, ix]))
            for m in res:
                res[m][iy, ix] = np.asarray(o[m])
    save[f'{name}__G'] = G
    for m, v in res.items():
        save[f'{name}__{m}'] = v
    meta[name] = dict(xa=gd['xa'], ya=gd['ya'], xlev=gd['xlev'], ylev=gd['ylev'],
                      s_cap_rows=[sg.s_cap(env, T, vy if gd['ya'] == 'mm' else sg.REF['mm']) for vy in gd['ylev']])
    print(f"  {name}: {ny}x{nx} cells, mean price {np.nanmean(res['price']):.2f}, "
          f"floor {100 * np.nanmean(res['floor']):.1f} %, short {100 * np.nanmean(res['short']):.1f} %", flush=True)

suffix = '_sales' if args.major_sales else ''
fn = os.path.join(args.out, f'bank_{job}_{args.group}{suffix}')
np.savez_compressed(fn + '.npz', **save)
with open(fn + '.json', 'w') as f:
    json.dump(dict(run=args.run_dir, job=job, group=args.group, S=S, k=k, K=mix['K'], T=T, n=n,
                   seed=prog.get('seed'), bank_salt=sg.BANK_SALT, comp_salt=sg.COMP_SALT, ref=sg.REF,
                   s_cap_ref=sg.s_cap(env, T, sg.REF['mm']), grids=meta,
                   seconds=round(time.time() - t0, 1)), f, indent=1)
print(f"market bank | {job} (seed {prog.get('seed')}, k={k}) | group {args.group} | S={S} | "
      f"{time.time() - t0:.0f} s -> {fn}.npz", flush=True)
