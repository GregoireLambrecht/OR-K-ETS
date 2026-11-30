import os
import jax
import jax.numpy as jnp

# ── LP benchmark switches (benchmark_lp.tex, Assumption 1); defaults = the study ──
# KETS_DETERMINISTIC=1: no noise (good price on its deterministic OU path, no
#   exogenous supply, no uncontrolled emissions).
# KETS_PENALTY=fixed: terminal penalty kappa^1 * shortage (a fixed fine, kappa^2 = 0)
#   instead of kappa^2 * shortage * A_avg; the scenario's kappa is then kappa^1 in USD/t.
# KETS_NO_MAJOR=1: no large producers (their weight is 0, the major has no mass).
# KETS_CAP_F_MULT: multiplies every type's trading limit C^f (Assumption 1(v)).
DETERMINISTIC = os.environ.get('KETS_DETERMINISTIC', '0') == '1'
PENALTY_MODE = os.environ.get('KETS_PENALTY', 'index')
assert PENALTY_MODE in ('index', 'fixed'), PENALTY_MODE
NO_MAJOR = os.environ.get('KETS_NO_MAJOR', '0') == '1'
# the scenario prior (layout v5): with probability PRIOR_EDGE a draw takes every coordinate from
# Beta(PRIOR_BETA, PRIOR_BETA) rescaled to the box (U-shaped: mass on the faces and corners),
# otherwise uniform on the box. 0 = the uniform prior of every run before 2026-11-28.
PRIOR_EDGE = float(os.environ.get('KETS_PRIOR_EDGE', 0.0))
PRIOR_BETA = float(os.environ.get('KETS_PRIOR_BETA', 0.5))
CAP_F_MULT = float(os.environ.get('KETS_CAP_F_MULT', 1.0))

# ── scenario layout (RUNS_SETTING.md) ──────────────────────────────────────────
# v4 (default, the PMFG and the major-minor runs before 2026-11-27):
#     gamma = (init_alloc, kappa, Afloor, mm_share); weights rounded on 20 agents.
# v5 (RUNS_SETTING.md): gamma = (c, s, Afloor, mm_share, kappa2): coverage ratio of
#     the total cap, the major's share of it, floor, market makers, penalty multiplier;
#     masses (0.8 - mm, 0.2, mm); allocation by (c, s); supply scaled at gamma_ref.
LAYOUT = os.environ.get('KETS_LAYOUT', 'v4')
assert LAYOUT in ('v4', 'v5'), LAYOUT
CTX_DIM = 5 if LAYOUT == 'v5' else 4
MAJOR_MASS_V5 = 0.2                      # m0, fixed (v5)
PRIV_MASS_V5 = 0.8                       # n_priv = PRIV_MASS_V5 - mm_share (v5)
C_MIN = float(os.environ.get('KETS_C_MIN', 0.3))
C_MAX = float(os.environ.get('KETS_C_MAX', 1.0))
S_MIN = float(os.environ.get('KETS_S_MIN', 0.0))
S_MAX = float(os.environ.get('KETS_S_MAX', 1.0))


KRW_TO_USD = 0.0007
GJ_TO_MHW_COAL = 8
GJ_TO_MHW_GAS = 6

EF_BASE = 0.85
EG_BASE = 0.37
CF_BASE = 47500*KRW_TO_USD
CG_BASE = 96600*KRW_TO_USD
KAPPA_BASE = 3

BM_FUEL = 0.8
BM_GREEN = 0.4
BM_UNIFORM = 1.0   # was 0.4 (until 2026-11-24): init_alloc is now the share of the year's full-fossil emissions

BM_RATIO = {'large': 0.75, 'base':0.13}


CAP_XI_BASE = 100
CAP_F_BASE = CAP_XI_BASE*EF_BASE*1.1
SIGMA_EPS_BASE = CAP_XI_BASE*EF_BASE/20

A0_BASE = 8637*KRW_TO_USD

THETA_P = 0.01
MU_P = 79
SIGMA_P = 0.0 if DETERMINISTIC else 6
P0 = 75


def generate_prices_ou(key, T):
    # D4: the shock must scale as sqrt(dt), like the drift scales as dt.
    # Without it the total variance of the path is 365 * sigma^2 / T instead of
    # 365 * sigma^2, so the good-price volatility changes with the discretisation
    # and the multigrid rungs T in {10, 30, 50} are not the same game.
    dt = 365/T
    shocks = jax.random.normal(key, (int(T),))

    def step(current_p, epsilon):
        next_p = (current_p
                  + THETA_P * (MU_P - current_p) * dt
                  + SIGMA_P * epsilon * jnp.sqrt(dt))
        next_p = jnp.maximum(next_p, 0.0)
        return next_p, next_p

    _, price_path = jax.lax.scan(step, P0, shocks)
    return jnp.concatenate([jnp.array([P0]), price_path])


P_SCALE_BASE = P0
A_SCALE_BASE = A0_BASE


THETA0_100_BASE = CAP_XI_BASE*EF_BASE
A_FLOOR_NULL = 0
A_FLOOR_BASE = A0_BASE

BIG_ON_PRIVATE = 18/100
BIG_MARKET_IMPACT = 7
MEAN_MARKET_IMPACT = 7*BIG_ON_PRIVATE + 1*(1-BIG_ON_PRIVATE)

def market_impact_base(f):
    coeff = 2
    return f/(CAP_F_BASE*MEAN_MARKET_IMPACT*coeff)

# ── market clearing (MARKET_CLEARING.md §2.1) ─────────────────────────────────
# The price is no longer moved by a reduced-form impact h(f): every agent
# submits a demand schedule and A_t clears aggregate trade against an exogenous
# net supply S_t = SIGMA_S * eps0_t * sqrt(dt) inside [Afloor, A_CEIL].
# market_impact_base / white_noise_A_base below are LEGACY on this branch.
A_REF       = A0_BASE        # pre-open price A^pre_0: tie-breaker / network input only
A_CEIL      = 200.0          # artificial ceiling (USD/tCO2), for existence only; must not bind
BETA_MIN    = 0.5            # floor on the schedule slope (normalised price units):
                             # full sell -> full buy within ~4/BETA_MIN * A_scale ~ 48 USD
CLEAR_ITERS = 30             # bisection halvings per side; float32 stalls after ~25-28
CLEAR_TOL   = 1e-5           # tolerance (USD/tCO2) for "on floor / on ceiling / flat"
SIGMA_S     = 0.05 * CAP_F_BASE * MEAN_MARKET_IMPACT   # net-supply scale, ~9.7 — TO CALIBRATE


def supply_noise_base(key, T):
    """Standard normal draws; scaled by SIGMA_S * sqrt(dt) in the clearing step."""
    if DETERMINISTIC:
        return jnp.zeros((T,))
    return jax.random.normal(key, (T,))


def white_noise_A_base(key, T):
    return jax.random.normal(key, (T,)) * 0.25

def idiosyncratic_noise_base(key, sigma_eps, T):
    if DETERMINISTIC:
        return jnp.zeros((T,))
    return jnp.abs(jax.random.normal(key, (T,)) * sigma_eps)

#Theta0,ef,eg,cf,cg,cap_f,cap_xi,sigma_eps,tec_control
PRIVATE_GENERATOR = [THETA0_100_BASE, EF_BASE, EG_BASE, CF_BASE, CG_BASE, CAP_F_BASE*CAP_F_MULT, CAP_XI_BASE, SIGMA_EPS_BASE, -1.0]
TEC_PRIVATE = 21/154

BIG_PUBLIC_GENERATOR = [7*THETA0_100_BASE, EF_BASE, EG_BASE, CF_BASE, CG_BASE, CAP_F_BASE*7*CAP_F_MULT, CAP_XI_BASE*7, SIGMA_EPS_BASE*7, -1.0]
TEC_PUBLIC = 141/188

# Financial institutions never emit: no production capacity (C^xi = 0) and no emission
# noise (sigma_eps = 0). Until 2026-11-27 both were 1e-5, so a financial institution
# ending with theta = 0 was short by a hair and its marginal allowance value was the
# full penalty (bug found by the Euler-residual test). The network inputs divide by
# (T C^xi + 1e-4) and (sqrt(T) sigma_eps + 1e-4), so 0 is safe.
MARKET_MAKER = [0, EF_BASE, EG_BASE, CF_BASE, CG_BASE, CAP_F_BASE*CAP_F_MULT, 0.0, 0.0, 0]

# v5 reference scenario (RUNS_SETTING.md §3): c_ref = 0.9 (the calibration's allocation, a share
# of full-fossil emissions for both producers), s_ref = s_cap(mm_ref): the major gets the same
# coverage as the private producers (x = s / s_cap = 1); Afloor 6, mm_share 0.4, kappa2 3.
def s_cap_v5(mm_share):
    """The major's share of full-fossil capacity emissions (the plotting variable s_cap)."""
    maj = MAJOR_MASS_V5 * BIG_PUBLIC_GENERATOR[6] * max(BIG_PUBLIC_GENERATOR[1], BIG_PUBLIC_GENERATOR[2])
    pri = (PRIV_MASS_V5 - mm_share) * PRIVATE_GENERATOR[6] * max(PRIVATE_GENERATOR[1], PRIVATE_GENERATOR[2])
    return maj / (maj + pri)


CTX_REF_V5 = (0.9, s_cap_v5(0.4), 6.0, 0.4, 3.0)

agent_templates = {
    'base': PRIVATE_GENERATOR,
    'large': BIG_PUBLIC_GENERATOR,
    'mm': MARKET_MAKER
}

import json
import os
from itertools import product

def generate_scenarios(scenarios_folder, base_config, sweep_params):
    os.makedirs(scenarios_folder, exist_ok=True)
    keys = sweep_params.keys()
    values = sweep_params.values()
    combinations = list(product(*values))
    for i, combo in enumerate(combinations):
        scenario = base_config.copy()
        name_parts = []
        for key, value in zip(keys, combo):
            scenario[key] = value
            name_parts.append(f"{key}_{value}")
        scenario_name = "_".join(name_parts)
        file_path = os.path.join(scenarios_folder, f"{scenario_name}.json")
        with open(file_path, 'w') as f:
            json.dump(scenario, f, indent=4)
    print(f"Successfully generated {len(combinations)} scenarios in '{scenarios_folder}'")


FP_WINDOW = 200   # sliding window size for fictitious play mixture

# ── kappa sweep range for the article study ──────────────────────────────────
# Training range is wider than the study range so kappa=0 is interior
# (not a boundary), forcing the network to learn the sell-vs-buy crossover:
# at kappa=0 allowances have no terminal value so the optimum is to dump them
# and burn fossil (P-cf = 41.75 vs P-cg = 7.38); above some kappa the firm
# holds allowances and switches green. Study range [0, 6].
# Narrowed from -1.2 to -0.5: padding of 0.5 already makes 0 interior, while
# -1.2 spent 14.3% of the prior (vs 6.5%) on a regime that is never studied.
# market-clearing branch: [0.8, 7.2]. Below kappa = 1 buying allowances is
# never optimal and the price should sit on the floor; starting at 0.8 keeps a
# slice of that regime in the box so the conditioner learns the switch at 1.
# Overridable per run (KETS_KAPPA_MIN/MAX, read once at import, like KETS_FLOOR_MAX).
KAPPA_MIN = float(os.environ.get('KETS_KAPPA_MIN', 0.8))
KAPPA_MAX = float(os.environ.get('KETS_KAPPA_MAX', 7.2))

# ── init_alloc training range ─────────────────────────────────────────────────
# D6: must NOT go below 0. theta_0 = 34*T*init_alloc for type 1 (238*T for
# type 2), so init_alloc < -2.75/T makes theta_0 < -cap_f and the admissible
# set [-min(theta, cap_f), cap_f] EMPTY. Unlike kappa < 0, which is a padded
# regime, init_alloc < 0 is an undefined one.
ALLOC_MIN = float(os.environ.get('KETS_ALLOC_MIN', 0.0))
ALLOC_MAX = float(os.environ.get('KETS_ALLOC_MAX', 1.2))

# ── Afloor training range ─────────────────────────────────────────────────────
# The price floor is a regulatory instrument, so it joins the context. The lower
# end is A0 (= A_FLOOR_BASE = 6.05): a floor below the initial price never binds
# at t=0 and the market is free to fall, which is the status quo. The upper end
# is the experiment — the study widens it in stages (20, then 30, then 40) and
# keeps the widest range whose exploitability still converges.
FLOOR_MIN = float(os.environ.get('KETS_FLOOR_MIN', 6.0))
# Set once, at import, from KETS_FLOOR_MAX. It must NOT be patched after import:
# `utils._G_HI` (the FiLM normaliser) and FIXED_SCENARIOS['floor_hi'] both
# capture it at import time, while environment.generate_context reads it at call
# time — patching later would leave the sampler and the normaliser disagreeing,
# silently training on a box the conditioner does not map to [-1, 1].
FLOOR_MAX = float(os.environ.get('KETS_FLOOR_MAX', 20.0))

# ── financial_inst (market-maker proportion) training range ───────────────────
# Enters the market as an aggregation WEIGHT, not as a population size — see
# ExogenousMarketEnvJAX.context_weights. Capped at half the block: past that the
# producers it is supposed to intermediate for stop being the market.
MM_MIN = float(os.environ.get('KETS_MM_MIN', 0.0))
MM_MAX = float(os.environ.get('KETS_MM_MAX', 0.5))

# ═════════════════════════════════════════════════════════════════════════════
# Rung 1 configuration  (see plan.md §6)
# Everything frozen except the policies: one scenario, one common-noise
# realisation, one population idiosyncratic set.
# ═════════════════════════════════════════════════════════════════════════════
GAMMA_REF = (0.5, 3.0)      # (init_alloc, kappa) — the single frozen PMFG
RUNG1_T_GRID    = (10, 30, 50)      # multigrid horizons; final horizon is 50
RUNG1_T_ITERS   = (2000, 2000, 2000)
RUNG1_T_LR      = (1e-3, 5e-4, 5e-4)
RUNG1_B         = 256       # BR training batch, per type, per gradient step
RUNG1_M         = 256       # paired rollouts per type for the exploitability
RUNG1_K         = 5         # FP iterations
RUNG1_WINDOW    = 200       # >= K, so the sliding window never binds
RUNG1_AGENTS    = 100       # agents per policy-block (type 2 gets 11, not 2)
NOISE_SEED      = 20260101  # seed for the frozen common noise / population idio
