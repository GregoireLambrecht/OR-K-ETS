"""PMFG audit over the exploitability-profile grid (major-minor market with clearing, layout v5).

The FP loop (and exploitability_profiles.py) scores the mixture against ONE conditional
best response per type, a FiLM network serving the whole scenario box: a restricted
deviation class, so its exploitability is a lower bound (and can come out negative where
that network generalises badly, e.g. the major at c = 0.30, s = 0.2, kappa2 = 1).

Here, at each scenario of the profile grid (the same Latin-hypercube design as
exploitability_profiles.py, checked against <run>/profiles/exploitability_profiles.npz),
a SPECIALIST best response per type is trained at that scenario only, against the frozen
mixture, with the FP's own budget and optimiser (minors: `iters` steps on a price bank of
`n_bank` markets cleared by the mixture, batch B; major: `iters_major` steps, batch B0,
re-clearing the market (strategic, job 1) or on the bank's frozen paths (price taker,
job 2); fresh initialisation, the FI from fi_warmstart.eqx, cosine lr). A specialist that
comes out below -se or stuck at no trade gets one fresh restart and the better of the two
is kept (the exploitability is a sup over deviations, every trained network is a lower
bound). The specialists are scored with the FP evaluator on the profiles' evaluation
block (same S, M, noise), so the numbers are row-paired with the profile figure.

Mixture: 'full' = every saved slot 0..K (the final FP mixture, K + 1 components);
'record' = slots 0..K-1 (what the profile scored policy_K against; then the generalist
value printed here reproduces the profile figure, a check).

    # one job per chunk of scenarios (30 scenarios, ~10 min each on one GPU)
    python3 pmfg_profiles.py --run-dir results_majmin/job1_T100_K100_n50_seed42 --scenarios 0 1 2 3 4
    # once every scenario is done: the npz + the boxplot figure (exploitability_profiles.py --replot)
    python3 pmfg_profiles.py --run-dir results_majmin/job1_T100_K100_n50_seed42 --merge

Outputs in <run>/pmfg/: scen_XX.json per scenario; after --merge, exploitability_profiles.{npz,json,pdf,png}
(the specialists' exploitability, same layout as the profile figure) and pmfg_vs_generalist.json.
"""
import os
import sys
import json
import time
import argparse
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument('--run-dir', required=True)
ap.add_argument('--out', default=None, help='default: <run>/pmfg')
ap.add_argument('--scenarios', type=int, nargs='*', default=None, help='scenario indices (default: all)')
ap.add_argument('--merge', action='store_true', help='merge scen_XX.json into the npz and draw the figure')
ap.add_argument('--clip-zero', action='store_true',
                help='merge: a specialist still below zero after its restart counts as 0 (the exploitability is >= 0)')
ap.add_argument('--mixture', choices=['full', 'record'], default='full')
ap.add_argument('--iters', type=int, default=None, help='minor BR steps (default: the run\'s)')
ap.add_argument('--iters-major', type=int, default=None, help='major BR steps (default: the run\'s)')
ap.add_argument('--bank', type=int, default=None, help='price-bank markets (default: the run\'s)')
ap.add_argument('--bank-chunk', type=int, default=8192)
ap.add_argument('--no-restart', action='store_true')
ap.add_argument('--restart-if', choices=['below-se', 'negative'], default='below-se',
                help='restart a specialist when E < -se (default) or when E < 0')
ap.add_argument('--seed', type=int, default=0)
# the design and evaluation block: must match exploitability_profiles.py
ap.add_argument('--levels', nargs='+', action='append', default=[], metavar='AXIS V')
ap.add_argument('--n-levels', type=int, default=6)
ap.add_argument('--reps', type=int, default=5)
ap.add_argument('--design-seed', type=int, default=0)
ap.add_argument('--design', choices=['lhs', 'oat'], default='lhs',
                help='lhs: Latin hypercube on the grid; oat: one lever at a time, the other axes uniform on the box '
                     '(majmin_eval_common.profile_design)')
ap.add_argument('--S', type=int, default=200)
ap.add_argument('--M', type=int, default=32)
ap.add_argument('--block-index', type=int, default=0)
args = ap.parse_args()

from majmin_eval_common import read_progress, set_env_from_progress
p0 = read_progress(args.run_dir)
assert p0['rung'] == 3, 'rung-3 run'
set_env_from_progress(p0, p0['floor_max'])
os.environ['KETS_CLEAR_ITERS'] = str(p0.get('clear_iters', 40))
out_dir = args.out or os.path.join(args.run_dir, 'pmfg')
os.makedirs(out_dir, exist_ok=True)

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import optax
from envs.environment import N_TYPES
from envs.environment_majmin import MINORS, MAJOR
from envs.models_majmin import USE_H, minor_policy, major_policy
from envs.base_params import NO_MAJOR
from utils import VERIFY_SEED, CTX_REF, _atomic_json, _hms, norm_gamma
from utils_majmin import (load_net, make_sim, make_buffers, make_evaluator, draw_markets,
                          STUCK_TOL, _tail)
from majmin_eval_common import make_env

T, n = int(p0['T_grid'][0]), int(p0['n_sim'])
env = make_env(T).set_T(T)
PT = bool(p0.get('major_price_taker', False))

# ── the design: exactly exploitability_profiles.py's ─────────────────────────
LAYOUT = (p0.get('setting') or {}).get('layout', 'v4')
COORDS = ['c', 's', 'Afloor', 'mm_share', 'kappa'] if LAYOUT == 'v5' else ['init_alloc', 'kappa', 'Afloor', 'mm_share']
box = dict(p0.get('gamma_box', {}))
box.setdefault('Afloor', [float(box.get('Afloor', [0, p0['floor_max']])[0]), float(p0['floor_max'])])
over = {v[0]: [float(x) for x in v[1:]] for v in args.levels}
AXES, FIXED = [], {}
for nm in COORDS:
    lo, hi = box[nm]
    if nm in over:
        AXES.append((nm, over[nm]))
    elif hi > lo:
        AXES.append((nm, [round(float(x), 4) for x in np.linspace(lo, hi, args.n_levels)]))
    else:
        FIXED[nm] = float(lo)
L_lev = len(AXES[0][1])
N = L_lev * args.reps
from majmin_eval_common import profile_design
RUN_SEED = int(p0.get('seed', 0))                # oat draws: shared by the jobs of one seed
G, lev_idx = profile_design(AXES, COORDS, FIXED, args.reps, args.design, args.design_seed, RUN_SEED)
N = len(G)
prof_npz = os.path.join(args.run_dir, 'profiles', 'exploitability_profiles.npz')
prof = None
if os.path.exists(prof_npz) and not args.levels and args.design == 'lhs':   # the default grid = the profile figure's
    prof = np.load(prof_npz)
    assert np.array_equal(prof['lev_idx'], lev_idx) and np.allclose(prof['G'], G), \
        'design differs from the profile figure (pass the same --levels/--n-levels/--reps/--design-seed)'

# ── merge: the npz in the profile format, then the figure ────────────────────
if args.merge:
    rel = np.full((N, N_TYPES), np.nan); se_rel = np.full((N, N_TYPES), np.nan); wrel = np.full(N, np.nan)
    gen = np.full((N, N_TYPES), np.nan); wgen = np.full(N, np.nan)
    missing = []
    for i in range(N):
        f = os.path.join(out_dir, f'scen_{i:02d}.json')
        if not os.path.exists(f):
            missing.append(i); continue
        r = json.load(open(f))
        rel[i] = r['E_rel']; se_rel[i] = r['se_rel']; wrel[i] = r['weighted']
        gen[i] = r['generalist_E_rel']; wgen[i] = r['generalist_weighted']
    assert not missing, f'scenarios not done: {missing}'
    raw_wrel = wrel.copy()
    if args.clip_zero:                           # exploitability >= 0: a deviator worse than the mixture -> 0
        w_types = np.asarray(p0['type_shares'])
        rel = np.maximum(rel, 0.0)
        wrel = (rel * w_types[None, :]).sum(1)
        print(f"clip at 0: {int((raw_wrel < wrel - 1e-12).sum())} scenarios changed; weighted mean {100 * raw_wrel.mean():+.2f} % -> {100 * wrel.mean():+.2f} %", flush=True)
    np.savez_compressed(os.path.join(out_dir, 'exploitability_profiles.npz'), G=G, lev_idx=lev_idx,
                        run_of=np.zeros(N, int), rel=rel, se_rel=se_rel, wrel=wrel, wrel_scen=np.full(N, np.nan),
                        run_dirs=np.array([args.run_dir]), axes=np.array([a for a, _ in AXES]))
    _atomic_json(os.path.join(out_dir, 'pmfg_vs_generalist.json'), {
        'mixture': json.load(open(os.path.join(out_dir, 'scen_00.json')))['mixture'],
        'specialist_weighted': {'mean': float(np.mean(wrel)), 'median': float(np.median(wrel)), 'max': float(np.max(wrel))},
        'generalist_weighted': {'mean': float(np.mean(wgen)), 'median': float(np.median(wgen)), 'max': float(np.max(wgen))},
        'per_type_mean_specialist': [float(np.mean(rel[:, j])) for j in range(N_TYPES)],
        'per_type_mean_generalist': [float(np.mean(gen[:, j])) for j in range(N_TYPES)],
        'negative_points_specialist': int(np.sum(rel < -se_rel))})
    print(f"specialists: weighted mean {100 * np.mean(wrel):+.2f} %, median {100 * np.median(wrel):+.2f} %, "
          f"max {100 * np.max(wrel):+.2f} % | generalist on the same mixture: mean {100 * np.mean(wgen):+.2f} %", flush=True)
    for j in range(N_TYPES):
        print(f"  type {j}: specialist mean {100 * np.mean(rel[:, j]):+.2f} %  generalist {100 * np.mean(gen[:, j]):+.2f} %", flush=True)
    cmd = [sys.executable, '-u', 'exploitability_profiles.py', '--run-dirs', args.run_dir, '--out', out_dir, '--replot',
           '--n-levels', str(args.n_levels), '--reps', str(args.reps), '--design-seed', str(args.design_seed), '--design', args.design]
    for lv in args.levels:
        cmd += ['--levels'] + lv
    sys.exit(subprocess.call(cmd))

# ── the mixture ──────────────────────────────────────────────────────────────
K = len(p0['records'])
nets = [[load_net(args.run_dir, i, j) for j in range(N_TYPES)] for i in range(K + 1)]
kmix = K + 1 if args.mixture == 'full' else K
bufs, stats = make_buffers(nets[:kmix])
minor_static = tuple(stats[j] for j in MINORS)
maj_static = stats[MAJOR]
minor_buf, maj_buf = tuple(bufs[j] for j in MINORS), bufs[MAJOR]
hist_minor = {j: [tr[j] for tr in nets[:kmix]] for j in MINORS}
generalist = nets[K]                             # the FP's last best responses (slot K)
sim = make_sim(env, minor_static, maj_static)
evaluate = make_evaluator(env, sim, tuple(p0.get('context', CTX_REF)), PT)
k32 = jnp.int32(kmix)

iters = args.iters or int(p0['iters'][0])
iters0 = args.iters_major or int(p0['iters_major'])
n_bank = args.bank or int(p0['n_bank'])
bank_chunk = min(args.bank_chunk, n_bank)
B, B0 = int(p0['B']), int(p0['B0'])
lr, lr_min = float(p0['lr']), float(p0['lr_min'])
s0 = float(p0['s0'])
s_minor = {j: float(env.reward_scale(j)) for j in MINORS}
js = jnp.array(MINORS)
scales = jnp.array([s_minor[j] for j in MINORS], jnp.float32)
fi_path = os.path.join(args.run_dir, 'fi_warmstart.eqx')
mm_warm = eqx.tree_deserialise_leaves(fi_path, minor_policy(jax.random.PRNGKey(0))) if os.path.exists(fi_path) else None
print(f"PMFG audit | {args.run_dir} | mixture '{args.mixture}' = slots 0..{kmix - 1} ({kmix} components) | "
      f"major {'price taker' if PT else 'strategic'}{' (none)' if NO_MAJOR else ''} | specialists: minors {iters} steps "
      f"x B={B} on a bank of {n_bank}, major {iters0} x B0={B0}, lr {lr:g}->{lr_min:g} | T={T} n={n} | "
      f"{N} scenarios, eval S={args.S} M={args.M} | devices {jax.devices()}", flush=True)


def opt_of(n_it):
    return optax.adam(optax.cosine_decay_schedule(lr, n_it, alpha=lr_min / lr))


# ── the FP's training stages (utils_majmin.fictitious_play_majmin), at one fixed scenario ──
@jax.jit
def bank_chunk_fn(kk, g):
    prior = lambda k_, b: jnp.broadcast_to(g, (b, g.shape[0]))
    kn, ku = jax.random.split(kk)
    gam, P, eps0, imaj, imin, ck = draw_markets(env, kn, bank_chunk, T, n, prior)
    u = jax.random.randint(ku, (bank_chunk,), 0, kmix)
    A, rho, H, _, _, _ = jax.vmap(
        lambda g, p, e, im, i0, i2, c, uu: sim(maj_buf, minor_buf, k32, g, p, e, im, (i0, i2), c, uu, False)
    )(gam, P, eps0, imaj, imin[0], imin[1], ck, u)
    out = {'gam': gam, 'P': P, 'A': A, 'rho': rho}
    if USE_H:
        out['H'] = H
    return out


def build_bank(g, kk):
    parts = [bank_chunk_fn(jax.random.fold_in(kk, c), g) for c in range(max(1, n_bank // bank_chunk))]
    return jax.tree_util.tree_map(lambda *x: jnp.concatenate(x), *parts)


opt_m = opt_of(iters)


@jax.jit
def minor_stage(p_stack, key_, bank):
    st = opt_m.init(p_stack)
    Nb = bank['A'].shape[0]

    def one(carry, it):
        p_, s_ = carry
        ks, kg = jax.random.split(jax.random.fold_in(key_, it))
        sel = jax.random.randint(ks, (B,), 0, Nb)
        H = bank['H'][sel] if USE_H else jnp.zeros((B, T, 3), jnp.float32)
        A, rho, P, gam = bank['A'][sel], bank['rho'][sel], bank['P'][sel], bank['gam'][sel]

        def loss(pst):
            def per(p, j, scale, kk):
                net = eqx.combine(p, minor_static[0])
                idio = jax.vmap(env.generate_idiosyncratic_noise, in_axes=(0, None, None))(
                    jax.random.split(kk, B), env.agent_params[j, 7], T)
                R = jax.vmap(lambda a, r, h, pp, ii, g: env.bind(g).rollout_minor(
                    net, j, a, r, h, pp, ii[None, :], norm_gamma(g))[0])(A, rho, H, P, idio, gam)
                return -jnp.mean(R) / scale
            per_t = jax.vmap(per)(pst, js, scales, jax.random.split(kg, len(MINORS)))
            return jnp.sum(per_t), per_t
        (_, per_t), g = jax.value_and_grad(loss, has_aux=True)(p_)
        upd, s_new = opt_m.update(g, s_, p_)
        return (eqx.apply_updates(p_, upd), s_new), per_t
    (pf, _), L = jax.lax.scan(one, (p_stack, st), jnp.arange(iters))
    return pf, L


opt_0 = opt_of(iters0)


@jax.jit
def major_stage(p, key_, g_fixed):
    """Strategic major (job 1): re-clears the market, myopic IFT gradient, as in the FP."""
    prior = lambda kk, b: jnp.broadcast_to(g_fixed, (b, g_fixed.shape[0]))
    st = opt_0.init(p)

    def one(carry, it):
        p_, s_ = carry
        gam, P, eps0, imaj, imin, ck = draw_markets(env, jax.random.fold_in(key_, it), B0, T, n, prior)

        def loss(pp):
            net = eqx.combine(pp, maj_static)
            r0 = jax.vmap(lambda g, P_, e, im, i0, i2, c: sim(
                net, minor_buf, k32, g, P_, e, im, (i0, i2), c, 0, True,
                myopic=True, ckpt=True)[3])(gam, P, eps0, imaj, imin[0], imin[1], ck)
            return -jnp.mean(r0) / s0
        l, g = jax.value_and_grad(loss)(p_)
        upd, s_new = opt_0.update(g, s_, p_)
        return (eqx.apply_updates(p_, upd), s_new), l
    (pf, _), L = jax.lax.scan(one, (p, st), jnp.arange(iters0))
    return pf, L


@jax.jit
def major_pt_stage(p, key_, bank):
    """Price-taking major (job 2): on the bank's frozen paths, as in the FP."""
    st = opt_0.init(p)
    Nb = bank['A'].shape[0]

    def one(carry, it):
        p_, s_ = carry
        ks, ki = jax.random.split(jax.random.fold_in(key_, it))
        sel = jax.random.randint(ks, (B,), 0, Nb)
        H = bank['H'][sel] if USE_H else jnp.zeros((B, T, 3), jnp.float32)
        A, rho, P, gam = bank['A'][sel], bank['rho'][sel], bank['P'][sel], bank['gam'][sel]
        im = jax.vmap(env.generate_idiosyncratic_noise, in_axes=(0, None, None))(
            jax.random.split(ki, B), env.agent_params[MAJOR, 7], T)

        def loss(pp):
            net = eqx.combine(pp, maj_static)
            R = jax.vmap(lambda a, r, h, pp_, i, g: env.bind(g).rollout_major(
                net, a, r, h, pp_, i * env.bind(g).major_mass(), norm_gamma(g)))(A, rho, H, P, im, gam)
            return -jnp.mean(R) / s0
        l, g = jax.value_and_grad(loss)(p_)
        upd, s_new = opt_0.update(g, s_, p_)
        return (eqx.apply_updates(p_, upd), s_new), l
    (pf, _), L = jax.lax.scan(one, (p, st), jnp.arange(iters0))
    return pf, L


def split_minor(p_stack):
    return {j: eqx.combine(jax.tree_util.tree_map(lambda x: x[a], p_stack), minor_static[0])
            for a, j in enumerate(MINORS)}


def stack_minor(nets_by_type):
    parts = [eqx.partition(nets_by_type[j], eqx.is_array)[0] for j in MINORS]
    return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *parts)


def train(g, key):
    """Specialists at the scenario g: (nets by type, tail losses by type)."""
    kb, km, k0, ki = jax.random.split(key, 4)
    ik = jax.random.split(ki, N_TYPES)
    m_init = {j: minor_policy(ik[j]) for j in MINORS}
    if mm_warm is not None:
        m_init[2] = mm_warm
    bank = build_bank(g, kb)
    pm, Lm = minor_stage(stack_minor(m_init), km, bank)
    sm = split_minor(pm)
    new = [None] * N_TYPES
    tails = [0.0] * N_TYPES
    tm = _tail(np.asarray(Lm))
    for a, j in enumerate(MINORS):
        new[j], tails[j] = sm[j], float(tm[a])
    pmaj = eqx.partition(major_policy(ik[MAJOR]), eqx.is_array)[0]
    if NO_MAJOR:
        new[MAJOR] = generalist[MAJOR]
    else:
        pf, L0 = major_pt_stage(pmaj, k0, bank) if PT else major_stage(pmaj, k0, g)
        new[MAJOR] = eqx.combine(pf, maj_static)
        tails[MAJOR] = float(_tail(np.asarray(L0)))
    del bank
    return new, tails


# ── the profiles' evaluation block ───────────────────────────────────────────
kv = jax.random.fold_in(jax.random.PRNGKey(VERIFY_SEED), args.block_index)
dummy = lambda kk, b: jnp.zeros((b, len(COORDS)), jnp.float32)
_, Pb, eps0b, imajb, iminb, _ = draw_markets(env, kv, args.S, T, n, dummy)
iminb = tuple(x[0] for x in iminb)
kE = jax.random.fold_in(kv, 100)
ieval = {j: jax.vmap(env.generate_idiosyncratic_noise, in_axes=(0, None, None))(
    jax.random.split(jax.random.fold_in(kE, j), args.M), env.agent_params[j, 7], T) for j in MINORS}


def score(new, i):
    g = jnp.asarray(G[i])
    b = dict(gam=jnp.broadcast_to(g, (args.S, g.shape[0])), P=Pb, eps0=eps0b, imaj=imajb, imin=iminb,
             ieval=ieval, S=args.S, ctx=[float(x) for x in G[i]])
    per_type, wr, clr, _ = evaluate(b, kmix, new, minor_buf, maj_buf, hist_minor)
    rel = [m['gap_relative'] for m in per_type]
    se = [m['gap_relative'] * m['gap_se'] / m['gap'] if m['gap'] != 0 else 0.0 for m in per_type]
    return rel, se, wr, per_type, clr


types_dev = [j for j in range(N_TYPES) if not (NO_MAJOR and j == MAJOR)]
w_ref = np.asarray(env.bind(jnp.asarray(p0.get('context', CTX_REF), jnp.float32)).context_weights())
for i in (range(N) if args.scenarios is None else args.scenarios):
    f = os.path.join(out_dir, f'scen_{i:02d}.json')
    if os.path.exists(f):
        print(f"  [{i:2d}] done already ({f})", flush=True)
        continue
    t0 = time.time()
    g = jnp.asarray(G[i])
    gen_rel, gen_se, gen_w, _, _ = score(generalist, i)
    best, tails = train(g, jax.random.fold_in(jax.random.PRNGKey(args.seed), i))
    rel, se, _, per_type, clr = score(best, i)
    restarted = []
    thr = (lambda j: -se[j]) if args.restart_if == 'below-se' else (lambda j: 0.0)
    bad = [j for j in types_dev if rel[j] < thr(j) or abs(tails[j]) < STUCK_TOL]
    if bad and not args.no_restart:
        alt, tails2 = train(g, jax.random.fold_in(jax.random.PRNGKey(args.seed + 1000), i))
        rel2, se2, _, _, _ = score(alt, i)
        for j in bad:                       # keep the better deviator of the two
            if rel2[j] > rel[j]:
                best[j] = alt[j]; restarted.append(j)
        if restarted:
            rel, se, _, per_type, clr = score(best, i)
    wr = float(sum(w_ref[j] * rel[j] for j in range(N_TYPES)))
    _atomic_json(f, {'scenario': i, 'gamma': [float(x) for x in G[i]], 'mixture': args.mixture, 'components': kmix,
                     'E_rel': rel, 'se_rel': se, 'weighted': wr, 'tails': tails,
                     'restart_tried': bad, 'restart_kept': restarted,
                     'generalist_E_rel': gen_rel, 'generalist_se_rel': gen_se, 'generalist_weighted': gen_w,
                     'per_type': per_type, 'price_mean': clr['A_cleared_mean'], 'seconds': time.time() - t0})
    print(f"  [{i:2d}] gamma {tuple(round(float(x), 2) for x in G[i])}: specialist E = "
          f"{100 * rel[0]:+.2f} / {100 * rel[1]:+.2f} / {100 * rel[2]:+.2f} %  weighted {100 * wr:+.2f} %  | generalist "
          f"{100 * gen_rel[0]:+.2f} / {100 * gen_rel[1]:+.2f} / {100 * gen_rel[2]:+.2f} %  weighted {100 * gen_w:+.2f} %  | "
          f"restart {bad}->{restarted}  price {clr['A_cleared_mean']:.1f}  [{_hms(time.time() - t0)}]", flush=True)
print(f"-> {out_dir}", flush=True)
