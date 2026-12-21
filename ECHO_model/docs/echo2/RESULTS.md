# Results: 32-basin experiments (EcoHydroGrad v1 vs EcoHydroGrad v2)

Status:
* Stage 1 (experiments A–D) and stage 2 (fixing B, §11) are complete on the 32 basins.
* **The recommended baseline is now B2** (§11): B with θαk log-uniform on [0.01, 10]. It was confirmed by blocked cross-validation.
* **The 671-basin runs have not been launched and should wait for review of this document.**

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
* Its recession exponent is further from the observed value than A's (b = 1.97 vs 1.57; observed 1.18), so recessions are too non-linear. §11.1 shows that part of this gap is a measurement artefact. With a fair metric B's b is 1.75 and A's 1.46; B2 brings it to 1.59.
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

* **The 770-day median for B is a mixture value (§11.1).** Within a basin, the four components' slow stores span about 11 days to 26 years. The weighted time scale hides a fast aquifer together with a near-constant-baseflow component. In B2 the weighted time scale is 162 days, and inter-annual carry-over is still close to observed (0.083 vs 0.068).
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
* **Structure.** EcoHydroGrad's HBV snow routine and causal gamma routing were kept instead of B26 Eqs. S1–S3 and S9. Interception remains an EcoHydroGrad addition. Bounding S_a by θcap (spill before ET) deviates from B26 and from their code. These choices are documented in AUDIT.md and EQUATIONS.md.
* **Identifiability.**
  * θwp and the slowest slow-store time scales are poorly identified.
  * θcap is partly prior-driven.
  * Realized aSrz capacity depends on the analysis window (WY2002–2014).

## 10. Recommendation before scaling to 671 basins

1. Use **B2** (`configs/experiments/B2.yaml`; §11) as the reliable observation-constrained baseline. B2 is EcoHydroGrad v2 with:
   * the corrected B26 equations;
   * θαk log-uniform on [0.01, 10];
   * Hargreaves demand;
   * exact operators;
   * the cached-state protocol.

   Results:
   * It matches v1 (A) on daily discharge (paired NSE −0.006, p = 0.62) and on recession shape.
   * It is better than A on low flows, log flows, ET dynamics and storage (§11.4).
   * It matches B in blocked cross-validation (pooled out-of-sample NSE 0.68 vs 0.69, paired p = 0.86) and is better on every low-flow diagnostic.

   It has 5× fewer weights than v1 and no non-physical dynamic network.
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
   * ~~address the over-nonlinear recession~~: partly a metric artefact and partly fixed by B2 (§11). What remains is in §11.5.
   * Done in stage 2: blocked cross-validation (§11.3); 3 seeds for every stage-2 variant.

## 11. Stage 2: fixing B → B2

Protocol and decision rules: EXPERIMENTS.md §4. The rules were written before any stage-2 run.
* Round 1: five single changes, 3 seeds each, official split.
* Round 2: blocked cross-validation (3 folds × 2 seeds). Fold k trains on two 6-year blocks and is evaluated on the third. The three held-out blocks are pooled into an 18-year out-of-sample record, WY1997–2014.
* Figures: fig14–fig16.
* Tables:
  * `results/echo2/eval/cv_summary.csv`
  * `cv_paired_tests.csv`
  * the stage-2 rows of `paired_tests.csv` and `experiment_table_test.csv`

### 11.1 Diagnosis of B's problems

1. **Part of the recession gap is a measurement artefact.** The exponent b is fitted on days inside decreasing spells of ≥ 5 days. Observed USGS low flows are reported to 2–3 significant digits, so flat days break the observed spells, while a smooth simulation keeps receding through deep baseflow.
   * Evaluated on the observed recession days, B's b is 1.75 rather than 1.97 (A: 1.46; observed 1.19).
   * Rounding the simulation to 2 significant digits gives 1.53. This overstates the artefact, because the rounded series has more flat days (14 %) than the observations (9 %).
   * The same artefact affects the low-flow recession ratio k_low (median Q_{t+1}/Q_t below Q30). B's 0.986 becomes 0.966 after rounding; observed 0.938.
   * A real gap remains in both: recessions are somewhat too non-linear, and baseflow recedes too slowly.

   New metrics: `rec_b_sim_obsdays`, `k_low_*`, `dry_frac_*` and `Q05_ratio` in `metrics_basin.csv`, for all runs.
2. **The mixture components act as parallel aquifers** (fig14a).
   * Within a basin, slow-store time scales span about 11 days to 26 years (median spread 2.2–2.5 orders of magnitude).
   * B's "770-day" weighted time scale therefore combines a fast aquifer and a near-constant-baseflow component.
   * Round 1 shows that this distribution is functional, not just an artefact: removing it costs log-flow skill (§11.2).
3. **θαk is at its lower bound** (0.1, B26 Table 1) for 61–72 % of component weight. The model wants still less bypass of the root zone at moderate wetness.
4. **θwp collapses** to 0.04–0.08 (§5), so the water-stress function is inactive.
5. **Interception** capacity INSC reaches about 3 mm/d (median), against GLEAM E_i bias +98 mm/yr.
6. **In drying rivers the low-flow bias is a runoff-generation problem, not a baseflow excess.**
   * In 06440200 and 07315200 (observed flow below 0.01 mm/d on 63 % and 79 % of days), B underestimates total flow by 61 % and 54 %, and the high-flow volume (FHV) by 74 % and 72 %.
   * These rivers flow mainly in rare large events. The storage-only partition (B26 Eq. 3) cannot generate infiltration-excess runoff from daily data, so the model spreads the water into slow baseflow instead.

### 11.2 Round 1: one change at a time (test WY2002–2005, 3 seeds)

Discharge columns: seed-mean of 32-basin medians (NSE seed range in brackets). Diagnostics: per-basin seed-median, then median over basins.

| Exp. | Change | NSE | KGE | NSE log Q | Low-flow bias % | b on obs. days (obs 1.19) | k_low (obs 0.940) | E_i bias vs GLEAM (mm/yr) | Rule 1 | Rule 2 | Adopted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | – | 0.707 (0.69–0.73) | 0.730 | 0.680 | +30 | 1.75 | 0.986 | +98 | – | – | – |
| B_n1 | one parameter set per basin (nmul = 1, as B26) | 0.633 (0.61–0.66) | 0.655 | 0.382 | +101 | 2.21 | 0.993 | +122 | fail | fail | no |
| B_gw1 | KF, PERC, KS shared: one aquifer | 0.689 (0.67–0.70) | 0.716 | 0.575 | +19 | 1.68 | 0.979 | +64 | fail | fail | no |
| B_ak | θαk log-uniform on [0.01, 10] | 0.699 (0.68–0.72) | 0.709 | 0.690 | +19 | 1.59 | 0.984 | +78 | fail (KGE −0.021) | pass | → round 2 |
| B_int | interception c_int · mean LAI | 0.679 (0.66–0.70) | 0.700 | 0.635 | +27 | 1.80 | 0.982 | −22 | fail | pass | no |
| B_wp | θwp ∈ [0.3, 0.7] (FAO-56) | 0.689 (0.67–0.71) | 0.718 | 0.666 | +34 | 1.65 | 0.980 | +106 | fail | fail | no |

Paired differences to B per basin are shown in fig16. Each change, and what it shows:
* **A single parameter set (B_n1) fails clearly.**
  * Paired NSE −0.047, log-flow NSE −0.26 (both p < 10⁻⁴).
  * The single slow store drifts to about 24 years, and recessions get worse, not better.
  * Within this framework the component mixture is necessary for skill. B26's single bucket per grid cell is not transferable to catchment discharge here.
* **One aquifer per basin (B_gw1) removes the time-scale spread** (one 124-day store), with unchanged NSE (paired +0.001, p = 0.83).
  * But log-flow NSE drops by 0.059 (p < 10⁻⁴), and none of the recession diagnostics improves.
  * Interpretation: the data favour a distribution of subsurface time scales. That is physically plausible for heterogeneous aquifers and well known to produce power-law recessions. The spread in B is not a defect to remove.
* **Lower θαk (B_ak) works as intended.**
  * Weight at the bound falls from 0.61–0.72 to 0.00–0.01; 29–37 % of weight (by seed) lies below the old bound 0.1.
  * Recession errors shrink: |b − b_obs| by 0.12 (p = 10⁻⁴), |k_low − k_obs| p = 0.006. Low-flow bias falls from +30 to +19 % (|bias| n.s.), and E_i bias falls by 15 mm/yr.
  * Paired NSE (−0.002, p = 0.25) and KGE (0.000, p = 0.66) are unchanged, but the seed-mean of median KGE is 0.021 lower, which fails rule 1. It was therefore sent to round 2 rather than adopted.
* **LAI-scaled interception (B_int) brings E_i to GLEAM's level** (bias −22 vs +98 mm/yr; |bias| −80 mm/yr, p < 10⁻³).
  * It costs skill: KGE −0.012 (p = 0.009), log-flow NSE −0.017 (p = 0.013), low-flow bias +10 points (p = 0.003).
  * Interpretation (hypothesis): B's large INSC removes small daily rain events before they reach the soil, acting as a threshold for runoff generation. Litter and soil-surface evaporation of small events is not part of GLEAM's canopy E_i.
  * Making interception realistic would need a replacement for that threshold. B2's E_int should be read as "canopy plus wet-surface evaporation", not canopy interception alone.
* **A literature prior on θwp (B_wp) is pushed to its new lower bound** (median 0.32), costs log-flow skill (−0.020, p = 0.017), and does not improve ET dynamics against FLUXCOM (Δ anomaly NSE 0.000, p = 0.19) or GLEAM (+0.004, p = 0.18).
  * Neither discharge nor the independent ET products support water stress starting at 30–70 % of θcap.
  * θwp stays unidentified, and its B26 range is kept.

### 11.3 Round 2: blocked cross-validation of B_ak against B

Pooled 18-year out-of-sample record (WY1997–2014; 2 seeds per fold; seed-mean of 32-basin medians; fig15):

| | B | B_ak (= B2) | paired difference (p) |
|---|---|---|---|
| NSE | 0.690 (0.686–0.693) | 0.682 (0.680–0.684) | −0.0004 (0.86) |
| KGE | 0.769 | 0.765 | −0.001 (0.71) |
| NSE of log Q | 0.653 | 0.675 | +0.028 (10⁻⁴) |
| worst-block NSE | 0.620 | 0.608 | −0.003 (0.43) |
| Low-flow bias % | +55 | +46 | \|bias\| −7.7 points (0.0009) |
| b on obs. days (obs 1.17) | 1.65 | 1.54 | \|error\| −0.12 (< 10⁻⁴) |
| k_low (obs 0.938) | 0.986 | 0.979 | \|error\| −0.003 (0.0007) |
| BFI (obs 0.418) | 0.408 | 0.413 | \|error\| −0.005 (0.002) |

* **B_ak passes the round-2 rule.** NSE and KGE are within 0.01 of B, there is no paired NSE loss, and the recession errors are not worse; in fact they are significantly better. It is adopted as **B2**.
* **This adoption is post hoc.** B_ak was selected for round 2 after seeing round-1 test results, and the pooled record includes the 4 test years used in round 1. The cross-validation, however, is a set of new trainings on different splits.
* **Per held-out block** (fig15c; seed-mean of 32-basin medians): B2 is slightly better in WY1997–2002 (0.700 vs 0.696) and WY2003–2008 (0.693 vs 0.686), and worse in WY2009–2014 (0.705 vs 0.725).
* **B is robust across periods.** Its out-of-sample skill on the 18-year record (NSE 0.69, KGE 0.77) is close to the single-split test value (0.71).

### 11.4 B2 against A and B (test WY2002–2005, 3 seeds)

| | A (EcoHydroGrad v1) | B | B2 |
|---|---|---|---|
| NSE (seed range) | 0.704 (0.66–0.74) | 0.707 (0.69–0.73) | 0.699 (0.68–0.72) |
| KGE / NSE log Q | 0.705 / 0.636 | 0.730 / 0.680 | 0.709 / 0.690 |
| Low-flow bias % | +47 | +30 | +19 |
| b on obs. days (obs 1.19) | 1.46 | 1.75 | 1.59 |
| k_low (obs 0.940) / BFI (obs 0.426) | 0.973 / 0.438 | 0.986 / 0.392 | 0.984 / 0.404 |
| ET anomaly NSE: FLUXCOM / GLEAM | 0.64 / 0.64 | 0.76 / 0.71 | 0.74 / 0.71 |
| E_i bias vs GLEAM (mm/yr) | +177 | +98 | +78 |
| GRACE TWSA r | 0.76 | 0.82 | 0.81 |
| θcap / realized aSrz capacity (mm) | 291 / 188 | 258 / 207 | 302 / 230 |
| ρ(realized capacity, mean LAI) / ρ(…, aridity) | 0.31 / −0.10 | 0.47 / −0.20 | 0.58 / −0.36 |
| slow-store time scale, weighted (d) / basins > 1 yr | – / 0 % | 770 / 56 % | 162 / 41 % |
| carry-over b (obs 0.068) | 0.046 | 0.076 | 0.083 |
| max \|closure\| over 19 years (mm) | 2.1 | 0.12 | 0.22 |

B2 − A, paired: NSE −0.006 (p = 0.62); log-flow NSE +0.050 (p = 0.008); |low-flow bias| −30 points (p = 2 × 10⁻⁴); recession |b| error +0.009 (p = 0.75; B was significantly worse than A here, +0.10, p = 0.014); GRACE r +0.020 (p = 0.034). The low-flow recession ratio of A remains closer to the observations (|error| +0.005, p = 0.007).

Physical reading of B2:
* With θαk < 0.1, α ≈ 1 until the bucket is close to full. Almost all liquid input enters the root zone, and the inaccessible stores are fed mainly by spill and by bypass near saturation.
* Accordingly, structural and realized capacities are 11–17 % larger than in B. The capacity–LAI and capacity–aridity relations are stronger, and the slow stores receive less water at moderate wetness and drain faster.
* Inter-annual carry-over stays close to observed, so "memory" is held more in the root zone and less in a near-constant groundwater component.

One-at-a-time sensitivity (fig12; ±0.1 in normalised parameter space, seed 1):
* In B2, mean root-zone storage is controlled by θcapb (0.20) and much less by θαk (0.06, against 0.23 in B). This is consistent with α ≈ 1 over most of the storage range.
* Low flows (Q5) are controlled mainly by the slow-store rate k_s (0.28) and θαk (0.22).
* θwp remains among the least influential parameters (Q5: 0.04).
* Because the θαk mapping changed from linear to logarithmic, the θαk sensitivities of B and B2 are not directly comparable.

All invariants hold for B2:
* exact operators;
* closure to round-off (at most 0.22 mm over 19 years in float32);
* non-negative states;
* every parameter receiving gradient (`tests/gradient_audit.json`);
* edge-case tests unchanged (`tests/physics_tests.json`).

### 11.5 What remains unfixed (honest list)

1. **Baseflow still recedes too slowly** (k_low 0.984 vs 0.940; A 0.973), even allowing for the metric artefact.
   * Neither a single aquifer nor a single parameter set fixes this within the B26 structure.
   * Groundwater uptake and riparian ET are excluded by the task. Observed low-flow recession is as fast in winter as in summer (0.933 both), so ET from groundwater is probably not the main missing process anyway.
2. **Drying, flashy rivers** (06440200, 07315200) need event runoff that a storage-only α cannot produce from daily forcing. A rain-intensity-dependent partition would be a scientific extension of B26 Eq. 3, not a correction, so it was not attempted.
3. **θwp (water stress) is not identifiable** from discharge, and an FAO-56 prior is not supported by FLUXCOM or GLEAM. **Interception** cannot be made GLEAM-consistent without losing skill (§11.2).
4. **Remaining caveats:**
   * B2 is post hoc (§11.3).
   * Its NSE is not better than B's; the gains are in low flows, log flows and recession shape.
   * With 32 basins, differences below about 0.01 NSE are not resolvable.

## 12. B2 on all 671 CAMELS basins (temporal test WY2002–2005)

**Setup.**
* Run at the user's request after reviewing the 32-basin results.
* Config `configs/experiments/B2_671.yaml`: B2 physics unchanged, batch 100, 60 iterations per epoch, 100 epochs, 3 seeds, CPU.
* Same train (WY2006–2014) and test (WY2002–2005) split as before.
* **This is a temporal test only.** All 671 basins are in training, so there is no spatial (ungauged-basin) hold-out.
* No basin was excluded. The 62 basins whose polygon and GAGES-II areas differ by more than 10 % are included (`data_cache/camels671/data_qa_report.json`).

**Outputs.**
* `results/echo2/eval671/` (metrics_basin, summary, storage_params_closure, summary_fig671_B2_671)
* `results/echo2/figures671/fig671_01` … `fig671_10`: NSE and KGE maps, ET correlation maps, ET scatter, hydrographs, skill vs climate, capacity, Budyko, baseflow, GRACE (list in MODEL_B2_README.md §8)

### 12.1 Discharge skill

| | Test WY2002–2005 | Train WY2006–2014 |
|---|---|---|
| NSE median (seed range) | 0.684 (0.681–0.686) | 0.714 (0.714–0.715) |
| KGE median (seed range) | 0.713 (0.701–0.719) | 0.752 (0.740–0.761) |
| NSE log Q | 0.650 | 0.650 |
| Basins with NSE > 0.5 / < 0 | 76 % / 7.6 % (51) | 82 % / 2.5 % |
| PBIAS / FHV / FLV (%) | −4.1 / −13.1 / +37 | −3.2 / −12.1 / +43 |
| Low-flow bias (%) | +40 | +54 |

The seed spread is small (≤ 0.006 NSE), much smaller than on 32 basins. The train–test gap is 0.03 NSE.

**Where the model fails.** Skill falls steeply with aridity (CAMELS PET/P):

| PET/P | n | NSE | KGE |
|---|---|---|---|
| ≤ 0.75 | 214 | 0.74 | 0.78 |
| 0.75–1.0 | 222 | 0.69 | 0.74 |
| 1.0–1.5 | 108 | 0.57 | 0.63 |
| > 1.5 | 127 | 0.27 | 0.26 |

* The 85 basins with runoff ratio < 0.1 have a median NSE of 0.05.
* 36 of the 51 basins with test NSE < 0 are in this group (71 %).
* Snow-dominated basins (frac_snow ≥ 0.3) do better than rain-dominated ones (NSE 0.75 vs 0.67).

This is the known weakness of daily bucket models in ephemeral, flashy rivers. It matches the event-runoff gap identified on 32 basins (§11.5, item 2).

**Comparison with the 32-basin run.**
* The 671-basin test median (0.684) is close to the 32-basin B2 value (0.699, seed range 0.68–0.72).
* The 32-basin set is stratified, not representative, so the two numbers do not measure the same thing.
* The NSE values are not comparable with published CAMELS benchmarks without matching the periods, forcing and protocol. None is claimed.

### 12.2 Evapotranspiration (fig671_03, fig671_04)

Mean annual ET is computed over WY2002–2014, using only months where both products are available.

| Reference | n | r | bias (mm/yr) | RMSE (mm/yr) |
|---|---|---|---|---|
| FLUXCOM X-BASE | 671 | 0.82 | +88 | 161 |
| GLEAM v4.3a | 671 | 0.87 | +76 | 141 |
| P − Q observed (Q coverage > 90 %) | 653 | 0.91 | +26 | 121 |
| Monthly vs FLUXCOM | 104 676 basin-months | 0.83 | +0.24 mm/d | 0.74 mm/d |

* The median basin ET-anomaly NSE is 0.79 against FLUXCOM and 0.72 against GLEAM.
* Interception is still too high: the bias against GLEAM E_i is +109 mm/yr (32 basins: +78).
* FLUXCOM and GLEAM are model products, not basin observations, and FLUXCOM is known to lie below P − Q. The positive bias against both products should therefore not be read as model error alone. The water-balance bias (+26 mm/yr) is the most direct check.

**Outliers in the water-balance panel.** Two groups of basins sit away from the 1:1 line.
* **Above the line at small P − Q.**
  * 38 basins have P − Q < 250 mm/yr. Most are wet Pacific Northwest, Cascade and Rocky Mountain snow basins (USGS regions 12 and 14) with an observed runoff ratio of 0.9–1.4.
  * Observed Q close to or above the forcing precipitation points to precipitation undercatch, or orographic underestimation, in the forcing.
  * B2 has no precipitation multiplier, so it cannot produce Q > P. It under-predicts discharge there (PBIAS −10 to −40 %), and its ET sits above P − Q.
  * This is a forcing limitation, not an ET-process error.
* **Below the line.** About 20 basins with P − Q of 600–1000 mm/yr, where B2 under-evaporates (simulated Q too high). These were not examined individually.

**Monthly ET (panel d).** In some dry-season months FLUXCOM is 2–4 mm/d while B2 is near zero. These are water-limited months where the bucket is empty. Whether FLUXCOM (upscaled from flux towers through remote-sensing and meteorological predictors, with no explicit soil water balance) or the model is closer to reality cannot be decided from these data.

### 12.3 Storage, recession and numerics

Values are per-basin medians over seeds, then the median over the 671 basins.

| | Observed | B2 (671) | B2 (32, §11.4) |
|---|---|---|---|
| b on observed recession days | 1.22 | 1.46 | 1.59 |
| k_low (low-flow recession ratio) | 0.939 | 0.974 | 0.984 |
| BFI | 0.426 | 0.380 | 0.404 |
| carry-over b | 0.109 | 0.080 | 0.083 |
| GRACE TWSA r | – | 0.80 | 0.81 |
| θcap / realized capacity (mm) | – | 288 / 200 | 302 / 230 |
| ρ(realized capacity, mean LAI) | – | 0.31 | 0.58 |
| ρ(realized capacity, aridity) | – | **+0.16** | −0.36 |

* **The capacity–aridity relation found on 32 basins does not hold on 671 basins.** The sign reverses (+0.16, and +0.06 for θcap). The LAI relation weakens but stays positive (θcap: 0.53; it is built into B26 Eq. 4). The −0.36 in §11.4 should be read as a small-sample result, not a property of B2.
* Baseflow still recedes too slowly (k_low 0.974 vs 0.939), as on 32 basins.
* GRACE: neighbouring basins share mascons, so the 671 r values are not independent. GRACE is not used as a per-basin observation.
* Numerics:
  * maximum |closure| is 0.76 mm over 19 years in float32;
  * minimum state is 0 in every basin;
  * all outputs are finite;
  * no training step was skipped in any seed.
* Groundwater drift: 27 basins have a slow-store trend of more than 10 mm/yr (minimum −117 mm/yr). This points to spin-up drift in very slow components. It is flagged here and was not investigated further.

### 12.4 Caveats

1. Temporal test only, with no spatial hold-out. Skill in ungauged basins is unknown.
2. B2 was chosen post hoc on 32 basins (§11.3). The 671-basin run is the first application of a fixed configuration and was not tuned here.
3. The forcing is not corrected for precipitation undercatch. This affects about 40 high-runoff-ratio basins.
4. The 62 basins with area mismatch are included. The SWE table remains quarantined and is not used.
5. The ET references are model products (§12.2).
