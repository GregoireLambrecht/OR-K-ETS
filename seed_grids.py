"""Shared definitions of the per-seed evaluation (market_bank.py, plot_seed.py, plot_paper.py).

Common-noise bank: the SAME markets for every seed, every job and every grid cell:
  noise key      fold_in(PRNGKey(VERIFY_SEED), BANK_SALT)  -> draw_markets (P, eps0, major and particle noise)
  component keys split(fold_in(PRNGKey(COMP_SEED), COMP_SALT), S); market m's major plays component m mod k
so market m of seed 42 and market m of seed 43 see the same common noise (paired across seeds and jobs).

gamma = (c, s, Afloor, mm_share, kappa). Reference: c = 0.8, Afloor = 6, mm = 0.2, kappa = 3 and
s = s_cap(mm), the equal-needs share (both producer types start with the same coverage), 0.70 at mm = 0.2.
Days 1..T-1 everywhere (day 0 follows the clearing convention).
"""
import numpy as np

BANK_SALT = 20261130
COMP_SALT = 7
REF = dict(c=0.8, Afloor=6.0, mm=0.2, kappa=3.0)

# levels of the slightly truncated box (trunc1)
LEV = {'c': [0.35, 0.47, 0.59, 0.71, 0.83, 0.95], 'mm': [0.05, 0.13, 0.21, 0.29, 0.37, 0.45],
       'Afloor': [1.0, 3.6, 6.2, 8.8, 11.4, 14.0], 'kappa': [1.5, 2.3, 3.1, 3.9, 4.7, 5.5],
       's': [0.10, 0.26, 0.42, 0.58, 0.74, 0.90]}
X_LEV = [round(0.1 * i, 2) for i in range(16)]                 # x = s / s_cap, 0 .. 1.5
S_LEV_MAJOR = [0.25, 0.40, 0.55, 0.70, 0.85, 1.00]

# market heatmaps: (name = metric, x lever, y lever); s = s_cap(mm) unless s is a lever
HEATMAPS = [('vol', 'c', 'mm'), ('turnover', 'c', 'mm'), ('floor', 'c', 'Afloor'),
            ('blocked', 'Afloor', 'mm'), ('short', 'c', 'kappa'), ('price', 's', 'mm')]
# price paths at the reference, and at c = 0.5
PATHS = [('ref', 0.8), ('c50', 0.5)]
GROUPS = ('heat', 'major_x', 'major_s', 'paths')


def full_capacity(env, T):
    ap_ = np.asarray(env.agent_params)
    return T * ap_[:, 6] * np.maximum(ap_[:, 1], ap_[:, 2])


def s_cap(env, T, mm):
    """Equal-needs share: the major's share of full-capacity dirty emissions."""
    import jax.numpy as jnp
    full = full_capacity(env, T)
    w = np.asarray(env.bind(jnp.asarray([0.8, 0.5, 6.0, mm, 3.0], jnp.float32)).context_weights())
    return float(w[1] * full[1] / (w[0] * full[0] + w[1] * full[1]))


def gamma(env, T, c=None, Afloor=None, mm=None, kappa=None, s=None, x=None):
    c = REF['c'] if c is None else c
    Afloor = REF['Afloor'] if Afloor is None else Afloor
    mm = REF['mm'] if mm is None else mm
    kappa = REF['kappa'] if kappa is None else kappa
    if s is None:
        s = (1.0 if x is None else x) * s_cap(env, T, mm)
    return np.asarray([c, s, Afloor, mm, kappa], np.float32)


def grids(env, T, group):
    """{grid name: dict(xa, ya, xlev, ylev, G (ny, nx, 5) with NaN rows where s > 1)}."""
    out = {}

    def make(name, xa, ya, xlev, ylev):
        G = np.full((len(ylev), len(xlev), 5), np.nan, np.float32)
        for iy, vy in enumerate(ylev):
            for ix, vx in enumerate(xlev):
                g = gamma(env, T, **{xa: vx, ya: vy})
                if g[1] <= 1.0 + 1e-6:
                    G[iy, ix] = g
        out[name] = dict(xa=xa, ya=ya, xlev=list(map(float, xlev)), ylev=list(map(float, ylev)), G=G)

    if group == 'heat':
        for met, xa, ya in HEATMAPS:
            make(f'heat_{met}', xa, ya, LEV[xa], LEV[ya])
    elif group == 'major_x':
        xmax = 1.0 / s_cap(env, T, REF['mm'])               # c panel: x up to s = 1 at the reference mm
        xl = [v for v in X_LEV if v <= xmax + 1e-6]
        if xl[-1] < xmax - 1e-3:
            xl.append(float(xmax))
        make('major_x_c', 'x', 'c', xl, LEV['c'])
        make('major_x_mm', 'x', 'mm', X_LEV, LEV['mm'])     # cells with s > 1 stay NaN (hatched)
    elif group == 'major_s':
        make('major_s_c', 's', 'c', S_LEV_MAJOR, LEV['c'])
        make('major_s_mm', 's', 'mm', S_LEV_MAJOR, LEV['mm'])
    elif group == 'paths':
        for nm, c in PATHS:
            make(f'paths_{nm}', 'c', 'mm', [c], [REF['mm']])
    else:
        raise ValueError(group)
    return out
