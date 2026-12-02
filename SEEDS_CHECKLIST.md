# Equilibrium analysis: what to produce for every seed

## Pipeline (since 2026-11-30)

One command per seed submits everything as many small SLURM jobs chained by dependencies:

```
./submit_seed.sh SEED                       # production
SMOKE=1 ./submit_seed.sh SEED               # K = 3, tiny budgets, into results_majmin_smoke/
ONLY="euler bank plot" ./submit_seed.sh 42  # selected stages on runs already trained
python3 plot_paper.py --root results_majmin # (sbatch, CPU) paper figures over all seeds -> results_majmin/figs
```

| Stage | Jobs | Time limit each |
|---|---|---|
| train | job 1: 13 chunks of 8 FP iterations (K = 100); job 2: 10 × 15 (K = 150); job 3: 5 × 40 (K = 200); resumable (`--max-new-iters`) | 3h30 |
| trainfigs | convergence + price-path figures of each training run | 20 min |
| audit | PMFG OAT trunc1, 30 jobs of 5 scenarios per job (jobs 1 and 2), then a CPU merge | 3h / 2h |
| job3 | exact exploitability + LP comparison, drop 100 | 30 min |
| euler | prior block, full mixture + last 50 | 30 min |
| bank | `market_bank.py`, per job × {heat, major_x, major_s, paths}, S = 1024 | 30 min |
| plot | `plot_seed.py` + exploitability / job 3 / Euler figures (CPU) | 20 min |

Layout:

```
results_majmin/
  seed<N>/job1 job2 job3/   training: progress.json, policy_*.eqx, fi_warmstart.eqx, losses/, train_figs (figs/)
  seed<N>/data/             raw data: audit_job{1,2}/, job3_exact_drop100/, job3_lp_drop100/, euler/,
                            bank_<job>_<group>.{npz,json} (per cell AND per market)
  seed<N>/figs/             validated per-seed figures
  figs/                     paper figures over seeds (plot_paper.py)
  shared/job4_lp/           the LP benchmark (seed-independent)
  archive_2026-11-30.tar.gz old runs, to delete later
```

**Common-noise bank** (`seed_grids.py`): the same 1024 markets (noise key `BANK_SALT`, component keys
`COMP_SALT`) for every seed, job and cell, so market m is paired across seeds. `plot_paper.py` aggregates
market statistics in both orders: `_ms` (statistic over markets per seed, then mean over seeds, t-CI over
seeds) and `_sm` (per-market mean over seeds, then statistic over markets, CI over markets).
All market metrics use days 1..T-1.

The sections below describe each output and the seed-42 values (computed before the pipeline; seed 42's
bank data is regenerated with the shared bank).

## Details

What the first equilibrium-analysis subsection uses, and the exact commands to reproduce it
on a new seed. Reference seed: 42.
- Job 1: `job1_T100_K100_n50_seed42`, uniform prior.
- Job 3: `job3_fine_ceil100_T100_K200_n50_seed42`.

The article shows the **weighted exploitability**, with boxplots over seeds and the **mean as a red dot**.
The target is most red dots below 5 %.

Run every Python step with sbatch on a compute node, never on the login node:
- account `torch_pr_567_general`;
- `--gres=gpu:1` for steps that simulate. The figure scripts run on CPU.

Figure style for the paper:
- white background;
- no titles;
- large axis labels set tight to the axes;
- NYU palette (`~/NYU_COLORS.md`): violets for exploitability, blues for prices.

The design draws depend on the run's seed through `profile_design(..., run_seed)`:
- different seeds give different scenarios, as intended;
- job 1 and job 2 of the same seed share the same scenarios.

## Boxes and design (fixed for all seeds)

**Slightly truncated box ("trunc1"),** one lever at a time (`--design oat`):
- 6 levels × 5 repetitions per lever, so 5 levers × 30 = **150 scenarios** for jobs 1 and 2;
- for each scenario, the other levers are drawn uniformly within the box;
- evaluation uses `--S 400` markets per scenario.

```
TRUNC1="--levels c 0.35 0.47 0.59 0.71 0.83 0.95 --levels s 0.10 0.26 0.42 0.58 0.74 0.90 \
        --levels Afloor 1 3.6 6.2 8.8 11.4 14 --levels mm_share 0.05 0.13 0.21 0.29 0.37 0.45 \
        --levels kappa 1.5 2.3 3.1 3.9 4.7 5.5"
```

**Job 3:** c in 35–90 % (the LP comparison breaks down at 95 %) and financial institutions in 5–45 %.
- κ¹ keeps its full range, 60–80.
- That is 3 levers × 30 = 90 scenarios.

```
JOB3BOX="--levels c 0.35 0.46 0.57 0.68 0.79 0.90 --levels mm_share 0.05 0.13 0.21 0.29 0.37 0.45"
```

## 1. Job 1: exploitability over K (convergence)

- **Data:** none beyond the run itself; it reads `<run>/progress.json`, block `prior`.
- **Weighting:** per-type gaps are clipped at 0, then weighted 0.4 / 0.2 / 0.4.
- **Figure:** log y-axis, violet, no 5 % line.

```
python3 paper_exploit_figs.py --run-dir results_majmin/<job1 run> --out results_majmin/<job1 run>/paper_figs
```

- **Output:** `paper_figs/convergence_weighted_prior.{pdf,png}`.
- **Seed 42 values:**
  - 1.07 % at k = 100;
  - 1.58 % mean over the last 10 iterations;
  - first below 5 % at k = 24.
- **Note:** this is the FP generalist best response, so it is a lower bound.

## 2. Job 1: weighted-exploitability boxplot (specialist audit, slightly truncated box)

Each scenario gets its own best response (PMFG specialist):
- single budget: 8000 minor steps, 4000 major steps, the run's defaults;
- full mixture;
- restart if the first specialist is negative.

The merge clips negative per-type values to 0 before weighting.
Plan about 20–25 GPU-minutes per scenario, split into jobs of 15 scenarios.

```
for i in 0 15 30 45 60 75 90 105 120 135; do
  RUN=results_majmin/<job1 run> ARGS="--out results_majmin/<job1 run>/pmfg_oat_trunc1 --mixture full \
    --design oat --S 400 --restart-if negative $TRUNC1 --scenarios $(seq -s ' ' $i $((i+14)))" \
    sbatch --time=12:00:00 run_pmfg_profiles.sh
done
# after all of them (sbatch --dependency=afterok:...):
RUN=results_majmin/<job1 run> ARGS="--out results_majmin/<job1 run>/pmfg_oat_trunc1 --merge --clip-zero \
  --design oat --S 400 $TRUNC1" sbatch --time=00:30:00 run_pmfg_profiles.sh
# paper figure (violet, weighted only, one row):
python3 paper_exploit_figs.py --run-dir results_majmin/<job1 run> \
  --audit results_majmin/<job1 run>/pmfg_oat_trunc1 --out results_majmin/<job1 run>/paper_figs
```

**Saved per scenario,** in `pmfg_oat_trunc1/`:
- `scen_XX.json`;
- the merged `exploitability_profiles.npz` (G, lev_idx, clipped rel / wrel);
- `pmfg_vs_generalist.json`.

**Outputs:**
- the per-type figure `pmfg_oat_trunc1/exploitability_profiles.png`;
- the paper figure `paper_figs/boxplot_weighted.{pdf,png}`.

**Seed 42 values:** mean 4.21 %, median 3.66 %, max 14.9 %. The generalist on the same scenarios gives 1.17 %.

**For the seed-level boxplot,** keep from each seed:
- the 30 per-box means (5 levers × 6 levels);
- the overall mean;
- all of them taken from `exploitability_profiles.npz` (`wrel`, `lev_idx`).

## 3. Job 3: price-to-LP + exact exploitability (drop 100)

Both computations drop the first 100 best responses (tail average of the mixture) and use the same 90 scenarios.
The figure script checks that the two runs hold the same scenarios.

```
R=results_majmin/<job3 run>
python3 job3_exact_exploitability.py --run-dir $R --out $R/oat_trunc1/exact_c90_drop100 \
  --design oat --drop-first 100 $JOB3BOX
python3 job3_lp_compare.py --run-dir $R --out $R/oat_trunc1/lp_compare_c90_drop100 \
  --design oat --drop-first 100 --c-range 0.35 0.90 --mm-range 0.05 0.45
python3 job3_lp_figure.py --lp $R/oat_trunc1/lp_compare_c90_drop100 \
  --exact $R/oat_trunc1/exact_c90_drop100 --out $R/oat_trunc1/figure_job3_c90_drop100
```

**Saved:**
- `exact_c90_drop100/{exact.json, exploitability_profiles.npz}`, with the exact LP best response per scenario and per type;
- `lp_compare_c90_drop100/lp_compare.json`, with the price, holdings and production distances per scenario.

**Figure:** `figure_job3_c90_drop100.{pdf,png}`.
- Top row: price distance to the LP, in blues.
- Bottom row: exact weighted exploitability, in violets.

**Seed 42 values:**
- exploitability mean 4.08 % (median 3.64 %, max 10.5 %);
- price distance median 1.49 %, mean 1.96 %, max 7.1 %.

For comparison, without the drop the exploitability mean is 5.26 %.

## 4. Job 1: Euler / price-martingale residuals on the prior

Two figures, both on the `prior` block (200 markets):
- the full mixture;
- the last 50 best responses.

Each figure has two panels: the residual over the days on top, the residual against f/C^f below.
- Blue is "Marginal Penalty" (private producers).
- Violet is "Price Martingale" (financial institutions).

```
python3 euler_residual.py --run-dir results_majmin/<job1 run> --blocks prior            # full mixture
python3 euler_residual.py --run-dir results_majmin/<job1 run> --blocks prior --last 50  # last 50 BR
```

**Outputs,** in `<run>/euler/`:
- `euler_prior.{pdf,png,npz}` and `summary.json`;
- `euler_prior_last50.{pdf,png,npz}` and `summary_last50.json`.

**Seed 42 values,** private-producer mean over the interior orders (neither near capacity nor rationed):

| Mixture | Mean residual | Days with 0 outside the 95 % CI |
|---|---|---|
| Full mixture | +0.7 % | 1 of 100 |
| Last 50 | +1.6 % | 1 of 100 |

Financial institutions are at about 0 % in both.

**Caveat:** each call rewrites `summary{_lastN}.json` with only the blocks it ran, so run all the blocks you need in one call.
Avoid fixed scenarios where the price floor binds (e.g. floor 5 with price ≈ 5.75): there the Euler condition only holds as an inequality.

## 5. Job 1: market outcomes over the levers (heatmaps)

The full mixture plays S markets per cell with **common noise**: the same draws in every cell.
- The two plotted levers use the slightly truncated box's levels (6 × 6).
- The other levers stay at **γ_ref**: c = 0.8, A^floor = 6, mm_share = 0.2, κ² = 3.
- The major's share is the **equal-needs share** s_cap(mm). It gives both producer types the same initial coverage, is recomputed in every cell, and is 0.70 at mm = 0.2.
- The exception is the price map, where s itself is a lever.

```
python3 market_heatmaps.py --run-dir results_majmin/<job1 run> --S 10      # --metrics <subset> to redo some only
```

| Figure | Levers | Metric |
|---|---|---|
| `heatmap_vol` | c × mm_share | std over the year of the daily log-returns of A_t |
| `heatmap_turnover` | c × mm_share | volume traded over the year (rho_b · B) / Θ_tot |
| `heatmap_floor` | c × A^floor | share of days with A_t at the floor |
| `heatmap_blocked` | A^floor × mm_share | Σ_t G_t on floor days / Θ_tot |
| `heatmap_short` | c × κ² | share of emitting firms short at year end, mass-weighted over private producers and the major |
| `heatmap_price` | s × mm_share | average cleared price over days 1..T−1 |

**Outputs:** `<run>/heatmaps/heatmap_*.{pdf,png}` and `heatmaps.json`, which holds the grids.

**Style:** NYU sequential blue, with the value written in each cell.

**Seed 42, S = 10:**

| Metric | Range | Main pattern |
|---|---|---|
| Volatility | 9.8–13.5 % | |
| Turnover | 9–61 % | falls with c, rises with mm |
| Days at the floor | 0–42 % | driven by c |
| Blocked volume | 3.8–13.8 % | |
| Firms short | 17–71 % | falls with c and κ² |

The S = 10 runs were a quick first pass. Use more markets for the article: the 1024-market runs took a few minutes.

## 6. Major: price distortion and price paths (job 1 vs job 2)

**Setup**
- Job 1 (strategic major) and job 2 (price-taking major) are both played with their **full mixtures**.
- They share the same randomness: common noise, particle noise and one component key per market.
- Market m's major plays component m mod k_j for job j.
- Reference: c = 0.8, A^floor = 6, κ² = 3, mm = 0.2, x = 1, where s = x · s_cap(mm).
- Days 1..T−1 only.

```
python3 major_figures.py --job1 results_majmin/<job1 run> --job2 results_majmin/<job2 run> --S 1024 --fig1-only --axis x
python3 major_figures.py --job1 results_majmin/<job1 run> --job2 results_majmin/<job2 run> --S 1024 --fig1-only --axis s
python3 price_paths.py --run-dir results_majmin/<job1 run>       # and the same for job 2
```

**Price distortion** Δ_A = mean(A^{job1} − A^{job2}) / mean(A^{job2}), in %.
- Each cell shows ± the 95 % confidence-interval half-width, clustered by market. Values whose interval excludes 0 are in bold.
- Panel (a) is c × x. Panel (b) is mm × x.
- **x version:** x = 0, 0.1, …, 1.5.
  - In panel (a), x stops at x_max = 1/s_cap(0.2), where s = 1.
  - In panel (b), cells with s > 1 are hatched.
  - The x = 1 line is dashed.
- **s version:** s ∈ {25, 40, …, 100 %}. The dashed line follows s_cap(mm).
- **Output:** `<job1 run>/major_figs/fig_major_price_distortion_{x,s}` and `major_fig1_{x,s}.json`.

**Price paths at the reference:** mean, 10–90 % band and 6 sample paths over 1024 markets, with the floor line.
- **Output:** `<run>/paper_figs/price_paths_ref_full.{pdf,png,json}`.

The figure of the major's orders at a typical state (`major_figures.py` without `--fig1-only`) is still pending. It first needs a check of the realized orders: at the mean state the orders imply about +0.2 C^{f,0} per day, but the simulated holdings stay flat at about 1.06 N^0.

## Not used in this subsection (for reference)

- Generalist OAT profiles on full / trunc1 / trunc2: `exploitability_profiles.py --design oat` → `<run>/oat/`.
- Job 2 (`job2_T100_K150_n50_seed42`):
  - same audit, in `pmfg_oat_trunc1/`;
  - mean 4.31 %, median 4.32 %, max 10.5 %.
