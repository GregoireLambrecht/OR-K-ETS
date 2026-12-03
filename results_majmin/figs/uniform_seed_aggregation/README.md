# Five-seed figures for the original Job 1

This folder contains 31 figures, each in PDF and PNG. Thirty combine seeds 1, 2, 3, 4, and 42; `price_paths_ref_job1_seed42` shows seed 42 alone. Job 1 uses the original uniform scenario prior, 100 trading days, 100 fictitious-play iterations, and 50 simulated agents per minor type. The full mixture has 101 components including the initial policy. In each market the strategic public producer draws one component for the trading horizon. The minor populations retain their population-control mixtures.

## Averaging and uncertainty

The market figures with an `_ms` or `_sm` suffix use the same 1,024 market draws at every seed within an evaluation. Each market index has matching exogenous noise and policy draw keys across seeds.

| Suffix | Order of averaging | Pointwise 95% interval |
|---|---|---|
| `_ms` | Average markets within each seed, then average the five seed means. | Student's t interval across the five seed means. |
| `_sm` | Average seeds within each matched market, then average the 1,024 market means. | Student's t interval across the 1,024 seed-averaged markets. |

For these means, reversing the order leaves the point estimate the same. The first interval reflects variation across trained seeds. The second reflects variation across market draws conditional on the five trained policies. The intervals are pointwise by cell or day.

## Job 1 exploitability

| Figure | What it shows and how it was made |
|---|---|
| `convergence_weighted_job1` | Uniform-prior exploitability estimates recorded at each FP iteration using that iteration's learned best responses. Thin lines show individual seeds, the thick line shows their mean, and the shading shows a pointwise 95% t interval over seeds. The lower edge is clipped at 0.01% for display on the log axis. |
| `boxplot_weighted_job1` | Weighted exploitability estimated by the per-scenario specialist audit of each final mixture. For each lever level, average the five scenario estimates within each seed. The boxplot contains those five seed means. |
| `boxplot_exploitability_all_types_job1` | The same specialist-audit summaries in four rows, one for the weighted gap and one each for the public producer, private producer, and financial institution. |

The specialist audit fixes one of five levers at one of six levels and draws the other levers uniformly within the audit box. There are five draws per level, giving 150 scenarios per seed. Each scenario has newly trained specialist best responses and is evaluated on 400 markets. The normalized payoff gaps are clipped at zero per type. The weighted gap uses the reference population shares of 40% private producers, 20% public producer, and 40% financial institutions. The convergence figure uses the same clipping and weights. The audit scenario draws differ across seeds. Each box displays quartiles, the median line, and a red dot for the mean of the five seed means.

### Best-response runtime

On one GPU at seed 42 with 100 trading days and 50 simulated agents per minor type, the median wall time for a fixed-scenario round was **11 min 27 s** to train and score all three specialists. The median for one extended-scenario FP iteration was **11 min 30 s** across the full scenario box. Both medians use rounds without retries. Both runs used 8,000 optimizer steps for the minors, 4,000 for the major, and a 65,536-world price bank.

## Job 1 market heatmaps and price paths

The heatmaps use the saved Job 1 market banks. Every statistic is computed within a market first, then aggregated using either suffix. Daily market statistics and price paths show trading days 1–99.

| Figure stem | Quantity | Horizontal × vertical lever |
|---|---|---|
| `heatmap_price_job1` | Mean cleared allowance price in USD/tCO₂. | Public allocation share × financial-institution share |
| `heatmap_vol_job1` | Standard deviation of daily log price returns, in percent. | Cap coverage × financial-institution share |
| `heatmap_turnover_job1` | Executed market volume as a percentage of the allowance cap. | Cap coverage × financial-institution share |
| `heatmap_floor_job1` | Percentage of trading days at the price floor. | Cap coverage × price floor |
| `heatmap_blocked_job1` | Blocked volume at the floor as a percentage of the allowance cap. | Price floor × financial-institution share |
| `heatmap_short_job1` | Mass-weighted share of emitting producers short at year end, in percent. | Cap coverage × penalty multiplier |
| `price_paths_ref_job1` | Mean daily clearing price and its confidence band at cap coverage 80%. | Trading day |
| `price_paths_c50_job1` | The same price path summary at cap coverage 50%. | Trading day |
| `price_paths_ref_job1_seed42` | Seed 42 reference-scenario market paths, colored by the percentage of firms short at year end, with the daily mean and 10th/90th percentiles. | Trading day |

Both path scenarios use a price floor of 6 USD/tCO₂, a 20% financial-institution share, a penalty multiplier of 3, and the public sector's equal-coverage allocation share (s=s_{\mathrm{cap}}). Heatmap annotations show the mean and interval half-width.

The single-seed reference figure was copied from `results_majmin/seed42/figs/price_paths_ref_job1`, generated from the saved seed 42 Job 1 market bank by `plot_seed.py`.

## Live-clearing price distortion

The figures `price_distortion_replacement_x_{ms,sm}` and `price_distortion_replacement_cx_{ms,sm}` compare the original strategic major with a single price-taking replacement. For each seed, train one replacement on 65,536 frozen price and fill paths cleared under the full Job 1 mixture. In the held-out evaluation, pair 1,024 markets at each grid cell, with the same minor policies, policy draws, initial conditions, and shocks. The replacement plays from day zero. Both markets re-clear independently. For every pair, average the strategic price minus the replacement price over all 100 trading days, including day zero. The result is in USD/tCO₂. Positive values indicate a higher price with the strategic major.

The coverage panel varies cap coverage with financial-institution share fixed at 20%. The financial-institution panel varies that share with cap coverage fixed at 80%. Both panels fix the price floor at 6 and the penalty multiplier at 3. The two horizontal coordinates display the same simulated cells.

`price_distortion_replacement_mixed_{ms,sm}` places the coverage panel on the physical $cx$ axis and the financial-institution panel on the allocation $x$ axis. Both panels use one symmetric color scale in USD/tCO₂. Coverage-panel dots mark cells whose pointwise 95% interval excludes zero. Each feasible financial-institution cell displays its mean distortion and 95% interval half-width; bold means have intervals excluding zero. Hatched cells are infeasible. The dashed lines mark $cx=1$ and $x=1$, respectively. Neither panel has a title.

- `x` is the public allocation share (s) divided by its equal-coverage share (s_{\mathrm{cap}}). The figure annotates the mean and confidence-interval half-width. Hatched cells are infeasible allocations.
- `cx` multiplies (x) by cap coverage (c). The dashed line marks (cx=1), where initial public allowances equal the sector's full-capacity dirty emissions before noise. Dots mark cells whose pointwise interval excludes zero. Blank areas have no grid observations.

## Job 3 LP benchmark

`job3_lp_exploit` compares the deterministic no-major Job 3 with the LP benchmark after dropping slots 0–99 from the saved policy mixture. The top row shows relative RMS price distance to the equilibrium LP. The bottom row shows weighted exploitability from the LP deviation calculation. In each row, the five seed means at each lever level form the boxplot. The three columns vary cap coverage, financial-institution share, and the fixed fine.

## Euler price-change figures

The four `euler_prior{,_last50}_{ms,sm}` figures show the financial institutions' mean next-day price change relative to the average price through the current day. They group fully filled interior orders by trading day, excluding the first trading day. The purple band is a pointwise 95% Student's t interval, with `_ms` and `_sm` using the averaging orders described above. The `last50` variants evaluate the mixture of the last 50 best responses, while the other two use the full mixture.

An order is interior when $|f|/C^f\leq0.9$, $f\geq-0.9\theta_t$, and its side is fully filled. The saved aggregation data also retain the order-bin statistics, although the figures display only the daily series.

## Regeneration on the cluster

The input files are in `results_majmin/seed<N>/`. The plotter reads Job 1 checkpoints and the saved audit, market bank, replacement replay, and Job 3 LP files. With those data and the plotting code used for this batch, run the following from the repository root in a CPU Slurm job.

```bash
python3 plot_paper.py --original-job1 --seeds 1 2 3 4 42 \
  --out results_majmin/figs/uniform_seed_aggregation
```

The figure commits include the rendered PDFs and PNGs. The underlying run files and the local plotting changes used for this batch are stored in the cluster workspace.
