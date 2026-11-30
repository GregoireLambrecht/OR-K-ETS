"""Shared loading for the evaluation scripts of a finished major-minor run
(blind_major.py, policy_surfaces.py, tests/regression_majmin.py). Import AFTER setting the env variables
with `set_env_from_progress`."""
import os
import json


def read_progress(run_dir):
    with open(os.path.join(run_dir, 'progress.json')) as f:
        return json.load(f)


def set_env_from_progress(prog, floor_max):
    """Must run before JAX / the envs are imported (as plot_majmin_scenarios.py)."""
    os.environ['KETS_FLOOR_MODE'] = prog['floor_mode']
    os.environ['KETS_N_SIM'] = str(prog['n_sim'])
    os.environ['KETS_USE_H'] = '1' if prog.get('public_history_input', True) else '0'
    os.environ['KETS_FLOOR_MAX'] = str(floor_max)
    box = prog.get('gamma_box')            # runs trained on a non-default box
    if box:
        for nm, ev in (('init_alloc', 'ALLOC'), ('kappa', 'KAPPA'), ('Afloor', 'FLOOR'), ('mm_share', 'MM'),
                       ('c', 'C'), ('s', 'S')):
            if nm not in box:
                continue
            os.environ[f'KETS_{ev}_MIN'] = str(box[nm][0])
            if nm != 'Afloor':
                os.environ[f'KETS_{ev}_MAX'] = str(box[nm][1])
    st = prog.get('setting')               # LP-benchmark switches (envs/base_params.py)
    os.environ['KETS_LAYOUT'] = (st or {}).get('layout', 'v4')
    if 'A_CEIL' in prog:
        os.environ['KETS_A_CEIL'] = str(prog['A_CEIL'])
    if st:
        os.environ['KETS_DETERMINISTIC'] = '1' if st['deterministic'] else '0'
        os.environ['KETS_PENALTY'] = st['penalty']
        os.environ['KETS_NO_MAJOR'] = '1' if st['no_major'] else '0'
        os.environ['KETS_CAP_F_MULT'] = str(st['cap_f_mult'])
        os.environ['KETS_CTX_REF'] = ' '.join(str(v) for v in st['ctx_ref'])
        os.environ['KETS_PRIOR_EDGE'] = str(st.get('prior_edge', 0.0))
        os.environ['KETS_PRIOR_BETA'] = str(st.get('prior_beta', 0.5))
    if 'floor_max' in prog:
        assert abs(float(prog['floor_max']) - float(floor_max)) < 1e-9, \
            f"--floor-max {floor_max} != training floor_max {prog['floor_max']}"


def make_env(T):
    from envs.base_params import (generate_prices_ou, A0_BASE, P0, market_impact_base,
                                  supply_noise_base, idiosyncratic_noise_base,
                                  A_SCALE_BASE, P_SCALE_BASE)
    from envs.environment_majmin import MajorMinorEnv
    from utils import CTX_REF
    return MajorMinorEnv(kappa=CTX_REF[1], T=T, generate_P_func=generate_prices_ou, A0=A0_BASE,
                         P0=P0, market_impact_func=market_impact_base,
                         generate_eps0_func=supply_noise_base,
                         generate_eps_idiosyncratic_func=idiosyncratic_noise_base,
                         A_scale=A_SCALE_BASE, P_scale=P_SCALE_BASE,
                         agent_per_policy=20).set_T(T)


def load_mixture(run_dir, prog, drop_first=0):
    """Final mixture: saved slots drop_first..K (k = K + 1 - drop_first components), in K_MAX buffers."""
    from envs.environment import N_TYPES
    from envs.environment_majmin import MINORS, MAJOR
    from utils_majmin import load_net, make_buffers
    K = len(prog['records'])
    nets = [[load_net(run_dir, i, j) for j in range(N_TYPES)] for i in range(K + 1)]
    nets = nets[drop_first:]
    bufs, stats = make_buffers(nets)
    return dict(K=K, k=len(nets), nets=nets, drop_first=drop_first,
                minor_buf=tuple(bufs[j] for j in MINORS),
                minor_static=tuple(stats[j] for j in MINORS),
                maj_buf=bufs[MAJOR], maj_static=stats[MAJOR])


def profile_design(AXES, COORDS, FIXED, reps, design, design_seed, run_seed=0):
    """Scenarios of the exploitability-profile figures. AXES: [(name, levels)] (the varied
    axes, one column each); FIXED: {name: value} (axes the box fixes).
    Returns G (N, len(COORDS)) and lev_idx (N, len(AXES)): lev_idx[i, a] = the level of
    axis a that scenario i belongs to in column a, -1 if it is not in that column.

    'lhs'  Latin hypercube: N = L * reps scenarios, every coordinate on a grid level, the
           same scenarios in every column (a column's box mixes the other axes' levels,
           edges included).
    'oat'  one lever at a time: for each axis a, level l and repetition r, axis a is fixed at
           l and the other varied axes are drawn uniformly on [min, max] of their levels (the
           evaluation box, i.e. the uniform prior restricted to it); N = len(AXES) * L * reps,
           each scenario in one column only. The draws depend on (design_seed, run_seed):
           the same for two runs of one seed (job 1 vs job 2), different across seeds."""
    import numpy as np
    L = len(AXES[0][1])
    assert all(len(v) == L for _, v in AXES), 'every axis needs the same number of levels'
    col = {nm: a for a, (nm, _) in enumerate(AXES)}
    if design == 'lhs':
        N = L * reps
        rng = np.random.default_rng(design_seed)
        lev_idx = np.stack([rng.permutation(np.repeat(np.arange(L), reps)) for _ in AXES], axis=1)
        G = np.stack([np.asarray(AXES[col[nm]][1], np.float32)[lev_idx[:, col[nm]]] if nm in col
                      else np.full(N, FIXED[nm], np.float32) for nm in COORDS], axis=1)
        return G, lev_idx
    assert design == 'oat', design
    rng = np.random.default_rng([int(design_seed), int(run_seed)])
    rows, idx = [], []
    for a, (nm_a, lev_a) in enumerate(AXES):
        for l, v in enumerate(lev_a):
            for _ in range(reps):
                g = []
                for nm in COORDS:
                    if nm == nm_a:
                        g.append(v)
                    elif nm in col:
                        lv = AXES[col[nm]][1]
                        g.append(rng.uniform(min(lv), max(lv)))
                    else:
                        g.append(FIXED[nm])
                rows.append(g)
                li = [-1] * len(AXES); li[a] = l; idx.append(li)
    return np.asarray(rows, np.float32), np.asarray(idx, int)
