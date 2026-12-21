# Results: 32-basin experiments (ECHO v1 vs ECHO v2)

Status: 32-basin stage complete. **The 671-basin runs have not been launched and should wait for review of this document.**

**Setup.** 32 stratified CAMELS basins (DATA.md); training WY2006–2014; test WY2002–2005, never used for training or model selection. Main experiments use 3 seeds, ablations 1 seed. The protocol is identical across experiments (EXPERIMENTS.md).

**How to read the numbers.** Two statistics are used.
* Discharge skill (§1 headline numbers and §2): for each seed, take the median over the 32 basins; report the mean of those medians over seeds, with the seed range (min–max) in parentheses.
* All other diagnostics, and every paired comparison: first the per-basin median over seeds, then the median over basins.

Paired comparisons use the same basins and a two-sided Wilcoxon signed-rank test (n = 32). Single-seed ablations are compared with the 3-seed median of B, so a small difference can reflect seed variability; check B's seed range before interpreting them.

Sources:
* `results/echo2/eval/experiment_table_test.csv`, `paired_tests.csv`, `storage_table.csv`, `sensitivity_oat.csv`, `metrics_basin.csv`, `storage_params_closure.csv`
* figures `results/echo2/figures/fig01`–`fig13` (PNG and PDF)

## 1. Main findings

1. **Corrected Blougouras equations (B) match the v1 baseline (A) on daily discharge with a simpler, fully static model, and improve low flows and ET/storage dynamics.** NSE: 0.71 vs 0.70, paired difference −0.005, p = 0.85. log-flow NSE: 0.68 vs 0.64, paired +0.032, p = 0.017. Q bias on observed low-flow days: +30 % vs +47 %, paired −35 percentage points, p = 0.001. Monthly ET anomaly NSE against FLUXCOM: 0.76 vs 0.64, p = 0.016. GRACE TWSA correlation: 0.82 vs 0.76, p = 0.039. B has no LSTM and no dynamic head: 10 416 trainable weights against v1's 51 860, of which at least 36 244 (LSTM and lgAttr) have no effect.
2. **v1 gets its discharge skill from the dynamic head and smooth operators, not from its equations.** The same equations implemented exactly and statically (A_v2) lose 0.05 NSE (p = 0.004) against A. B beats A_v2 on every discharge metric (log-flow NSE +0.16, p = 1e-7).
3. **Dynamic LAI did not improve discharge, and radiation-based demand made it worse (negative result).**
   * Adding h(LAI_t) and LAI-scaled interception (C_pet) leaves NSE statistically unchanged (paired −0.002, p = 0.75), lowers log-flow NSE by 0.05 (p = 4e-4) and raises low-flow bias by 29 percentage points (p = 2e-6).
   * Interception moves to the magnitude of GLEAM E_i (bias −33 mm/yr, against +98 for B and +177 for A).
   * Switching to Rn/λ demand (C) lowers log-flow NSE by another 0.03 and the ET anomaly NSE by 0.085 (p = 1.5e-4). Simulated winter ET becomes almost zero because winter net radiation is close to zero.
4. **Multi-output training (D) improved the ET fit but degraded discharge strongly (negative result).**
   * ET anomaly NSE: +0.16 (p = 2e-7).
   * Discharge NSE: 0.50 vs 0.69 for C (paired −0.07, p = 2e-5); bias: +27 %.
   * Per basin, the discharge gained almost exactly equals the ET lost (fig13).
   * The ET term alone (D_et) causes most of this. FLUXCOM's seasonal ET amplitude can only be matched by lowering annual ET, because the Rn/λ model cannot produce winter ET.
   * The TWSA term alone (D_tws) lowers NSE by 0.026 (p = 0.003) without significantly improving the TWSA correlation (+0.013, p = 0.35). This is consistent with mascon-scale GRACE carrying little basin-scale information.
5. **The training protocol, not the drift regulariser, limited groundwater memory in v1.**
   * At v1's weight (1e-3) the drift term is 5 × 10⁻⁵ of the loss, and B_drift is indistinguishable from B on discharge and memory.
   * Starting every warm-up from zero storage (B_zero) shortens the median slow-store time scale from 770 to 96 days. Only 28 % of basins (vs 56 %) keep a time scale above one year, and low-flow bias rises by 11 points (p = 0.016).
   * A drift penalty strong enough to matter (B_drift_strong, weight 1) suppresses storage dynamics: realized aSrz capacity −13 %, inter-annual carry-over 0.048 vs 0.076, TWSA amplitude −10 %, log-flow NSE −0.08 (p = 3e-5).
6. **Mass balance.** v2 closes to round-off: at most 0.93 mm over 19 years in float32 (≈ 5 × 10⁻⁵ of P), 10⁻¹³ mm in float64 tests, with no negative state. v1 creates 1.8 mm of water over 19 years (median; at most 2.1 mm) through its smooth operators. That is negligible for skill but systematic.
7. **Root-zone capacity.**
   * Realized aSrz capacity (Eq. 2) is 190–240 mm (basin median), below the structural θcap of 260–360 mm.
   * It increases with mean LAI in every experiment: Spearman ρ = 0.31 (A), 0.47 (B), 0.51 (C), 0.59 (D).
   * The relation also appears without the Eq. 4 prior (B_direct ρ = 0.28; A ρ = 0.31). It is therefore partly emergent from the data and partly imposed by Eq. 4.
   * Capacity decreases weakly with aridity (ρ = −0.10 to −0.45).

## 2. Discharge

| Exp. | NSE (seed range) | KGE | NSE log Q (seed range) | NSE monthly | PBIAS % | Low-flow bias % | Recession b (obs 1.18) | BFI (obs 0.43) |
|---|---|---|---|---|---|---|---|---|
| A | 0.70 (0.66–0.74) | 0.70 | 0.64 (0.62–0.65) | 0.81 | +4.0 | +47 | 1.57 | 0.44 |
| A_zero | 0.69 | 0.71 | 0.66 | 0.80 | +5.1 | +41 | 1.57 | 0.44 |
| A_v2 | 0.67 | 0.68 | 0.46 | 0.79 | +1.6 | +18 | 1.40 | 0.37 |
| **B** | 0.71 (0.69–0.73) | 0.73 | **0.68** (0.66–0.71) | 0.80 | −2.8 | **+30** | 1.97 | 0.39 |
| B_smooth | 0.71 | 0.71 | 0.65 | 0.80 | −4.6 | +22 | 1.91 | 0.37 |
| B_direct | 0.73 | 0.76 | 0.67 | 0.81 | −3.6 | +20 | 2.03 | 0.39 |
| B_drift | 0.73 | 0.73 | 0.65 | 0.81 | −3.9 | +22 | 1.90 | 0.39 |
| B_drift_strong | 0.71 | 0.74 | 0.59 | 0.81 | −0.1 | +19 | 1.90 | 0.34 |
| B_zero | 0.71 | 0.73 | 0.62 | 0.80 | +2.9 | +38 | 1.71 | 0.41 |
| C_pet | 0.67 (0.67–0.67) | 0.69 | 0.60 (0.59–0.60) | 0.81 | +1.8 | +59 | 2.68 | 0.41 |
| C | 0.69 (0.68–0.69) | 0.72 | 0.58 (0.52–0.62) | 0.81 | +2.5 | +73 | 2.65 | 0.42 |
| D_et | 0.57 | 0.56 | 0.27 | 0.63 | +18 | +348 | 5.67 | 0.59 |
| D_tws | 0.54 | 0.67 | 0.42 | 0.70 | +8.2 | +109 | 2.02 | 0.38 |
| D | 0.50 (0.49–0.52) | 0.54 | 0.30 (0.28–0.32) | 0.60 | +27 | +168 | 1.94 | 0.44 |

Low-flow bias is the Q volume bias on days when observed Q is at or below its 30th percentile. Recession b and BFI are per-basin seed-medians.

A's three seeds differ more (NSE 0.66–0.74) than B's (0.69–0.73).

B is not uniformly better:
* Its recession exponent is further from the observed value than A's (b = 1.97 vs 1.57; observed 1.18), so recessions are too non-linear.
* Its baseflow index is slightly low (0.39 vs 0.43).
* The low-flow gains come with a small loss of NSE in some humid basins (fig02).

Hydrographs (fig03) show the clearest failure of D: in the snow-affected basin 08269000 there is spurious winter flow, and low flows in the arid basin 06440200 are inflated.

## 3. ET, interception and the radiation-demand problem

* **ET dynamics.** Monthly ET correlation with FLUXCOM is 0.85 (A), 0.90 (B), 0.92 (C_pet), 0.91 (C) and 0.96 (D). Anomaly NSE is 0.64, 0.76, 0.76, 0.68 and 0.84.
* **ET bias.** All discharge-only models simulate more ET than FLUXCOM (+45 to +81 mm/yr). This is expected: FLUXCOM is on median 89 mm/yr below P − Q.
* **Interception.** v1 intercepts 177 mm/yr more than GLEAM E_i: INSC goes up to 5 mm d⁻¹ and snowmelt is also intercepted. B reduces the excess to +98 mm/yr; LAI-scaled interception (C_pet, C) gives −33 and −16 mm/yr.
* **Winter ET with Rn/λ.** In C (seed 1), Dec–Jan ET is 0.07–0.14 mm/d against 0.39–0.41 mm/d (FLUXCOM) and 0.57–0.64 mm/d (GLEAM). The spring peak is too high: seasonal amplitude 3.6 vs 2.6 mm/d. The Rn/λ demand (approximation A-1: FAO-56 Rn adjusted to ERA5-Land monthly means) cannot supply winter ET, which is partly advective or from sublimation. Hargreaves PET can (B: 0.42–0.45 mm/d in winter). The ERA5-Land adjustment fixes the monthly mean Rn, so this is not an artefact of the daily approximation alone. Rn/λ demand as in B26 Eq. 5 appears inadequate in winter for these basins.
* **Budyko.** No experiment violates the water limit (ET ≤ P) or the energy limit (ET ≤ PET or ≤ Rn/λ) on the training-period means. Median |ET_sim − (P − Q_obs)| is 20–24 mm/yr for A–C and 99 mm/yr for D (fig07).

## 4. Multi-output constraint (D, D_et, D_tws)

| Exp. | Q NSE | Q bias % | ET bias vs FLUXCOM (mm/yr) | ET anomaly NSE | TWSA r |
|---|---|---|---|---|---|
| C | 0.69 | +2.5 | +60 | 0.68 | 0.81 |
| D_et | 0.57 | +18 | −53 | 0.92 | 0.78 |
| D_tws | 0.54 | +8.2 | +39 | 0.67 | 0.81 |
| D | 0.50 | +27 | −9 | 0.84 | 0.83 |

Q columns use the discharge statistic; ET and TWSA columns use the per-basin statistic (see the note at the top).

Interpretation:
* The ET term enters the loss only as monthly anomalies, so it cannot directly target FLUXCOM's mean. It nevertheless lowers mean ET by 70–85 mm/yr (C → D). The model's only way to shrink its seasonal amplitude to FLUXCOM's is to reduce the warm-season peak; it cannot raise winter ET.
* With a closed water balance and fixed Daymet precipitation, the removed ET becomes discharge (fig13: points on dQ = −dET).
* B26 used a 1 − R² loss (variance-normalised MSE, which includes bias) with equal weights, and does not report discharge bias. Under the forcing and products available here, such a loss would push discharge further from the observations.
* The result shows that Daymet P, USGS Q and FLUXCOM ET are not mutually consistent at basin scale (DATA.md item 5). It also shows that the Rn/λ structure cannot reproduce FLUXCOM's ET seasonality.
* **Conclusion.** Multi-output training does not produce a more reliable observation-constrained baseline here. It moves the model toward the products and away from the discharge observations. A better ET constraint (energy-balance-consistent forcing, correlation-only terms, or GLEAM as an alternative) and the missing SWE would be needed before revisiting D.

## 5. Accessible storage and capacity

| Exp. | θcap (mm) | realized aSrz capacity (mm) | mean aSrz (mm) | ρ(capacity, mean LAI) | ρ(capacity, aridity) |
|---|---|---|---|---|---|
| A | 291 | 188 | 90 | 0.31 | −0.10 |
| B | 258 | 207 | 109 | 0.47 | −0.20 |
| B_direct | 271 | 216 | 119 | 0.28 | −0.07 |
| C_pet | 284 | 241 | 130 | 0.52 | −0.17 |
| C | 299 | 237 | 150 | 0.51 | −0.22 |
| D | 357 | 229 | 151 | 0.59 | −0.39 |

* The structural capacity θcap is reached rarely. Realized capacity is 65–80 % of θcap, and the spill before ET enforces S_a ≤ θcap.
* The learned partitioning exponent θαk ≈ 0.21–0.23 (B, C, D) keeps α high until S_a approaches θcap: α = 0.86 at S = 0.5 and 0.60 at S = 0.9.
* **ET stress is not identified from discharge alone.** The learned wetting point θwp is 0.04–0.08, so g(S) < 0.5 only when S_a < 2–4 % of θcap. ET is effectively limited by the storage running out rather than by a stress function. The one-at-a-time sensitivity (fig12) confirms that θwp barely affects any output, whereas θαk, θcapb and θefmax dominate mean storage and ET. In D, which is ET-constrained, θwp is also small (0.07).
* **Eq. 4 prior.** Removing it (B_direct) changes neither skill nor realized capacity. In this setting Eq. 4 acts as a mild regionalisation prior rather than a binding constraint, because θcapb absorbs it.

## 6. Groundwater memory and drought recovery

| Exp. | median 1/k_s (days) | basins with 1/k_s > 1 yr | carry-over b (obs 0.068) | ρ(b_sim, b_obs) |
|---|---|---|---|---|
| A (v1, k ≤ 0.3, at most 333 d) | – | 0 % (by construction) | 0.046 | 0.52 |
| A_v2 | 30 | 0 % | 0.036 | 0.56 |
| B | 770 | 56 % | 0.076 | 0.53 |
| B_zero | 96 | 28 % | 0.068 | 0.58 |
| B_drift | 322 | 50 % | 0.091 | 0.70 |
| B_drift_strong | 2946 | 88 % | 0.048 | 0.56 |
| C | 6740 | 81 % | 0.057 | 0.72 |
| D | 2163 | 78 % | 0.086 | 0.65 |

Carry-over b is the coefficient of the previous water year's P in Q_y = a·P_y + b·P_{y−1} + c, fitted over WY2002–2014. It is noisy: with 13 years per basin, the median |b_sim − b_obs| ≈ 0.04–0.08 is as large as the values, and B's seed range is 0.066–0.098. Treat it as indicative only.

* **v1 cannot represent multi-year memory.** Its slowest store empties in at most 333 days, and its inter-annual carry-over is about 30 % below observed. B's wider k_s range together with the cached-state protocol gives carry-over close to observed.
* **Very slow stores in C and D are weakly identified.** Time scales of 6–20 years over 9 training years make the slow store act like a constant baseflow. They are not evidence of real decadal aquifers. The trend of the slow store over 19 years is small (−0.5 to +0.3 mm/yr), so no spurious drift was learned.
* **The v1 drift regulariser is not the reason for v1's weak memory.** Its weight makes it irrelevant. A meaningful drift penalty does suppress memory and should not be used in drought-recovery studies.
* **Low flows in drought.** Simulated low-flow spells (below the observed 20th percentile) last 9.6 d in B against 10.7 d observed. In A they last 13.5 d, in C 2.4 d, and in D they do not occur. D's inflated low flows (+156 %) make it unsuitable for drought analysis.

## 7. Storage anomalies (GRACE)

The GRACE comparison uses basin-sampled mascon values (28 mascons for 32 basins). It is a regional consistency check, not a basin-scale validation (DATA.md item 6).

* TWSA correlation: A 0.76, B 0.82, C 0.81, D 0.83.
* Simulated TWSA amplitude: 64–81 mm against 61 mm for GRACE.
* HUC2-regional aggregates (fig05):
  * All models capture the seasonal cycle in the humid east (HUC 01, 02).
  * In HUC 12 (Texas Gulf) all models overestimate the seasonal amplitude about 2×.
  * The slow GRACE rise in HUC 06 (2008–2012) is missed by A and B. D, trained on TWSA, reproduces most of it, which shows that the v2 structure can represent it when storage parameters are pushed toward GRACE. This comes at the discharge cost described in §4.
  * The 2011–2014 decline in HUC 07 is missed by all models. It is a regional groundwater signal that a basin-scale model forced only by local precipitation, without deep storage or lateral groundwater, may not be able to reproduce; adding such a reservoir was explicitly deferred.

## 8. Numerics and differentiability

* **Edge cases** (`results/echo2/tests/physics_tests.json`): zero precipitation, zero storage, 500 mm/d for 3 days, 150 days of snowfall then melt, and 3 dry years. In exact mode every case has a daily residual ≤ 1.4e-13 mm, no negative flux or state, and S_a ≤ θcap. Snow accumulates exactly the snowfall (750 mm) and melts to zero. Under prolonged drought, S_a → 0 and the slow store recedes exponentially.
* **Smooth vs exact.** Smooth operators (B_smooth) produce flux and state values down to −8e-5 mm and recessions that never reach zero. Skill is not significantly different from exact (all paired p > 0.09). Exact operators are therefore preferred: they guarantee admissible states at no cost in skill.
* **Gradients.** All v2 parameters receive gradients, and autograd matches finite differences to about 1e-9 relative. No training step was skipped for non-finite loss or gradients in 2400 logged epochs.
* **Routing.** Water in transit at the end of the record is 0.2–1.0 mm and is included in the routed closure.

## 9. Limitations and uncertainties

* **Sample.** 32 basins, a 4-year test period, 3 seeds for the main runs and 1 seed for ablations. Differences smaller than the seed ranges (about 0.04 NSE) are not interpretable. B_direct, B_drift, B_smooth and B_zero are single-seed.
* **Test period.** WY2002–2005 lies before the training period and includes the 2002 drought. Skill on later droughts (2011–2012) is only seen in the training period.
* **Forcing and products.**
  * Daymet precipitation undercatch in mountain basins.
  * FLUXCOM and GLEAM are model products. FLUXCOM X-BASE is 0.5°, coarser than most basins.
  * LAI is about 70 % gap-filled (smooth), which limits what h(LAI_t) can contribute.
  * Rn is approximated (A-1).
  * There is no SWE target. The local SWE table is quarantined, and any earlier project result that used it should be re-checked.
* **Structure.** ECHO's HBV snow routine and causal gamma routing were kept instead of B26 Eqs. S1–S3 and S9. Interception remains an ECHO addition. Bounding S_a by θcap (spill before ET) deviates from B26 and from their code. These choices are documented in AUDIT.md and EQUATIONS.md.
* **Identifiability.**
  * θwp and the slowest slow-store time scales are poorly identified.
  * θcap is partly prior-driven.
  * Realized aSrz capacity depends on the analysis window (WY2002–2014).

## 10. Recommendation before scaling to 671 basins

1. Use **B** (ECHO v2 with the corrected B26 equations, Hargreaves demand, exact operators, cached-state protocol) as the reliable observation-constrained baseline. It matches v1 on daily discharge and is better on low flows, ET dynamics, storage and memory, with 5× fewer weights and no non-physical dynamic network.
2. Do not adopt Rn/λ demand (C) or multi-output training (D) until:
   * daily ERA5-Land net radiation is available;
   * winter ET is addressed, e.g. with an advective term or a PET-based demand floor;
   * a usable SWE target is restored;
   * the FLUXCOM–P–Q inconsistency is handled, e.g. with correlation-only ET terms, GLEAM, or a precipitation multiplier.
3. Keep dynamic LAI as an option only if observed (not gap-filled) LAI becomes available. With the current LAI it degrades low flows.
4. Do not use storage-drift regularisation for drought or recovery work.
5. Before the 671-basin run:
   * add more seeds for the single-seed ablations;
   * replace the 4-year test with blocked cross-validation (as in B26);
   * address the over-nonlinear recession (b = 1.97 vs 1.18), e.g. with a non-linear fast store or a percolation formulation that depends on S_f.
