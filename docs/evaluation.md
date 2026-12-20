# Evaluation and scientific limitations

The main archived run covers 671 CAMELS-US basins. Daily streamflow is assessed over October 1995–September 2010 following training from October 1980–September 1995. The reported closed EcoHydroGrad checkpoint is epoch 100; the comparison run is the archived soft-gate reference. These runs were not matched in every training setting, so the comparison is an empirical trade-off, not a controlled causal ablation.

| Metric | Closed | Soft gate |
|---|---:|---:|
| Median NSE | 0.6848 | 0.7199 |
| Median KGE | 0.6430 | 0.7503 |
| Median R² | 0.7310 | 0.7499 |
| Median low-flow NSE | -38.1052 | -10.3102 |
| Median high-flow NSE | 0.6020 | 0.6198 |
| Median process closure residual (mm/day) | 0.000183 | 0.030563 |
| Median cumulative relative WB error | 0.0000562 | 0.0124905 |
| Basins >1% WB error | 0 | 393 |

Source: [archived summary](../ECHO_model/results/ep100_benchmark/summary_compare.csv), [per-basin scores](../ECHO_model/results/ep100_benchmark/per_basin_metrics_compare.csv), [water-balance comparison](../ECHO_model/results/ep100_benchmark/water_balance_compare.csv).

## Architecture evaluation

[Original comparison table](../results/architecture_comparison.csv) includes closed EcoHydroGrad, soft-gate, minimal active root-zone and dynamic groundwater variants. Checkpoints and training budgets differ; do not treat this as a controlled ablation. Earlier [HBV](../results/hbv_ep10_summary.csv) and [Model 6](../results/model6_ep30_summary.csv) results are kept separately, not presented as the same checkpoint.

## Independent products

| Product | Valid basins | Median NSE | Median R² | Median KGE |
|---|---:|---:|---:|---:|
| FLUXCOM ET | 164 | 0.4677 | 0.7311 | 0.4470 |
| GRACE JPL TWSA | 164 | 0.3508 | 0.5049 | 0.4764 |

The original report also gives median MOD16 annual ET NSE 0.709 and median regional TWSA correlation 0.776. GRACE basin-scale comparisons are exploratory because the observations have coarse spatial support; mean TWSA NSE is negative (-9.0847), demonstrating heterogeneous performance. GLEAM and alternative GRACE products were unavailable for the original evaluation; no results are claimed for them. Some state-rich auxiliary diagnostics derive from epoch 60; the epoch-100 benchmark remains authoritative for discharge and closure. Storage-capacity estimates are learned quantities, not direct field observations.

## Figure provenance

Curated original PNGs were copied unchanged from the archived WRR reproducibility export. NSE/KGE maps clip values for presentation; consult the source tables for unmodified values. See [archive](https://github.com/pooniahemant/diff_hydro/tree/archive/pre-cleanup-20261205/WRR_paper_export/reproducibility_bundle) for the original figures, reports and evaluation scripts. No model retraining or new empirical results were generated during this cleanup.
