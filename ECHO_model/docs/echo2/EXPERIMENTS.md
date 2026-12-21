# Experiments on 32 CAMELS basins

All configurations are in `configs/experiments/*.yaml`. Run everything with `scripts/run_echo2_32basins.sh`, or a single experiment with `python -m echo2.train configs/experiments/<name>.yaml --seed <s>`. Add `--smoke` for 2 epochs × 3 iterations. Evaluate with `python -m echo2.evaluate`, then `python -m echo2.figures` and `python -m echo2.sensitivity B_s1 C_s1 D_s1`. Run the tests with `python -m echo2.tests_physics` and `python -m echo2.gradient_audit`.

## 1. Experiments

| Name | Model | What changes relative to the row above / the reference | Seeds |
|---|---|---|---|
| **A** | EcoHydroGrad v1 network and process module, unchanged (`echo2/baseline_v1.py`) | baseline, common protocol | 1, 2, 3 |
| **B** | EcoHydroGrad v2 | Corrected B26 equations: Eq. 3 (published α), Eq. 4 (θcap from mean LAI and slope), logistic g, Text S2 order, fast/slow inaccessible stores S4–S8, exact operators. Hargreaves PET demand, static interception, no dynamic parameters, no drift term. | 1, 2, 3 |
| **C_pet** | EcoHydroGrad v2 | B + dynamic LAI: h(LAI_t) in ET and LAI-scaled interception; demand still Hargreaves PET | 1, 2, 3 |
| **C** | EcoHydroGrad v2 | C_pet with radiation demand Rn/λ (B26 Eq. 5) | 1, 2, 3 |
| **D** | EcoHydroGrad v2 | C + multi-output loss: Q + 0.5·ET(FLUXCOM) + 0.25·TWSA(GRACE) | 1, 2, 3 |
| A_zero | EcoHydroGrad v1 | A with v1's own protocol (zero storage at the start of every warm-up) | 1 |
| A_v2 | EcoHydroGrad v2 code | v1 equations (preprint α, direct θcap, linear stress, ET before spill, 3-way split, K ∈ [0.003, 0.3]) with exact operators and no dynamic head or drift term | 1 |
| B_smooth | EcoHydroGrad v2 | B with v1 smooth operators | 1 |
| B_direct | EcoHydroGrad v2 | B with θcap learned directly in [10, 1500] mm (no Eq. 4 prior) | 1 |
| B_drift | EcoHydroGrad v2 | B + v1 storage-drift regulariser (weight 1e-3) | 1 |
| B_zero | EcoHydroGrad v2 | B with zero storage at the start of every warm-up | 1 |
| B_drift_strong | EcoHydroGrad v2 | B + drift regulariser at weight 1.0 (1000 × v1), to test whether drift penalties suppress memory | 1 |
| D_et | EcoHydroGrad v2 | D without the TWSA term (Q + ET) | 1 |
| D_tws | EcoHydroGrad v2 | D without the ET term (Q + TWSA) | 1 |

The C_pet/C split, B_drift_strong and D_et/D_tws were added after the first results (D's discharge degradation and the drift question) to isolate causes; they use the same protocol.

The C_pet/C split is an addition to the requested A–D sequence. It separates the effect of dynamic LAI from the effect of changing the demand from Hargreaves PET to Rn/λ.

SWE is not a target in D: no usable SWE data exist locally (DATA.md). The 671-basin runs were not launched, as instructed.

## 2. Common protocol (identical for all experiments)

* **Data.** The same 32 basins, Daymet forcing, attributes (35 CAMELS attributes z-scored over 671 basins) and discharge.
* **Periods.** Spin-up 1995-10-01 … 2001-09-30 (forcing only). Test WY2002–2005 (2001-10-01 … 2005-09-30). Training WY2006–2014 (2005-10-01 … 2014-09-30). The test period is never used for training, early stopping or model selection; the final checkpoint is evaluated.
* **Budget.** 100 epochs × 18 iterations × 16 basins, i.e. 1800 updates. Each update uses a 365-day target window that starts on the first of a month, preceded by a 365-day warm-up; both lie inside the training period. Adadelta (lr = 1, ρ = 0.9) as in EcoHydroGrad v1. One CPU thread per run.
* **Initial states (`init: cache`).** The state at the start of each warm-up is taken from a cache. The cache is built from a gradient-free continuous run over 1995-10-01 … 2014-09-30, which starts from the recycled spin-up (EQUATIONS.md §8), and is refreshed every 5 epochs with the current parameters. This makes the slow stores in training consistent with the evaluation run. EcoHydroGrad v1 started every warm-up from zero storage (A_zero, B_zero). For A, the same cache is built with v1's own process module; the v1 warm-up still runs through v1's separate `simhyd_analysis` module, as in v1.
* **Discharge loss.** EcoHydroGrad v1 `RmseLossComb(α = 0.25)`: 0.75·RMSE(Q) + 0.25·RMSE(log10(√Q + 0.1)), with NaN observations masked. The v1 auxiliary losses (drift and dynamic-head penalties) stay in A.
* **D loss terms.**
  * ET: monthly means of simulated ET over complete months in the target window, against FLUXCOM X-BASE. Both series have their window mean removed: L_ET = Σ(s′ − o′)²/Σo′², averaged over basins. The long-term bias is not constrained, because FLUXCOM is 89 mm yr⁻¹ below P − Q (DATA.md).
  * TWSA: the same anomaly form on monthly total storage against GRACE. Each basin is weighted by 1/(number of selected basins in its dominant mascon), so one mascon counts once. The weights 0.5 (ET) and 0.25 (TWSA) were fixed a priori, not tuned.
* **Evaluation.** One continuous gradient-free run per trained model from the recycled spin-up state, for all experiments alike. Metrics come from `echo2/evaluate.py`:
  * Discharge: NSE, KGE, NSE of log Q, PBIAS, and FHV/FLV/FMS (Yilmaz et al., 2008).
  * Low flow: spell duration below the observed 20th percentile, recession exponent b of −dQ/dt = aQ^b, median recession ratio, and Lyne–Hollick BFI.
  * ET: monthly r, bias and anomaly-NSE against FLUXCOM and GLEAM; interception bias against GLEAM E_i.
  * Storage: TWSA r and amplitude against basin-sampled GRACE, plus HUC2-regional plots; θcap, realized aSrz capacity (Eq. 2), mean aSrz and slow-store time scale.
  * Balances: Budyko position, and water-balance closure before and after routing.

## 3. Reproducibility

Every run directory `results/echo2/runs/<name>_s<seed>/` contains:
* `config_resolved.json`
* `train_log.csv`, with per-epoch total, Q, ET, TWSA and auxiliary loss, skipped steps and seconds
* checkpoints `model_ep{25,50,75,100}.pt`
* `predictions.npz`, with daily mixed outputs, states and fluxes for 1995-10-01 … 2014-09-30, per-component parameters and mixture weights

Seeds control the network initialisation (torch), batch sampling (numpy `default_rng(seed)`) and window selection. The data cache, basin list and code are versioned on branch `echo2-blougouras-physics`; the EcoHydroGrad v1 baseline is tagged `echo-v1-baseline`.

## 4. Stage 2: fixing B (decision rules fixed before training)

Diagnosis of B, from the stage-1 predictions:
* The four mixture components act as parallel aquifers. Within a basin, slow-store time scales 1/k_s range from about 11 days to 26 years (median spread 2.2 orders of magnitude). This mixture of exponentials produces the over-non-linear recessions and a near-constant baseflow floor where the observed river nearly dries up (for example 06440200 and 07315200, zero on 63 % and 79 % of days).
* Part of the stage-1 recession gap is a measurement artefact. Observed low flows are quantised, so flat days break observed recession spells, while smooth simulations keep receding. Rounding B to 2 significant digits lowers its b from 1.9–2.2 to about 1.5. Evaluated on the observed recession days, it is 1.58–1.81.
* θαk sits at its lower bound (0.1) for 60–72 % of component weight, and θwp is at or near 0.01 for 26–37 %.
* The static interception capacity INSC reaches up to 5 mm/d (median about 3 mm/d), against GLEAM E_i bias +98 mm/yr.

New evaluation metrics, added to every run including the old ones:
* `rec_b_sim_obsdays`: b of the simulation on the observed recession days.
* `k_low_obs` and `k_low_sim`: median daily recession ratio below the 30th flow percentile.
* `dry_frac`: fraction of days with Q < 0.01 mm/d.
* `Q05_ratio`: ratio of simulated to observed 5th-percentile flow.

Round 1: one change at a time relative to B, 3 seeds each, same protocol as §2.

| Config | Single change | Target problem |
|---|---|---|
| B_n1 | nmul = 1 (one parameter set per basin, as in B26) | parallel-aquifer artefact; interpretable single bucket |
| B_gw1 | KF, PERC, KS shared by the 4 components (one aquifer, heterogeneous root zone) | parallel-aquifer artefact |
| B_ak | θαk log-uniform on [0.01, 10] | θαk bound |
| B_int | interception capacity c_int · mean LAI, c_int ∈ [0.05, 0.5] mm per unit LAI | excess interception |
| B_wp | θwp ∈ [0.3, 0.7] (FAO-56 depletion fraction p = 0.3–0.7) | inactive water stress |

Decision rules, fixed before any stage-2 training run:
1. **Skill safeguard.** On the test period, a change is rejected if:
   * its seed-mean of 32-basin median NSE or KGE is more than 0.01 below B's; or
   * the paired Wilcoxon test on per-basin seed-median NSE shows a significant loss (p < 0.05 with a negative median difference).
2. **Target improvement.** A change that passes rule 1 is adopted only if it moves its target diagnostic toward the observations (paired test where applicable):
   * B_n1 and B_gw1: |k_low_sim − k_low_obs|, `rec_b_sim_obsdays` − b_obs, LowFlowBias, BFI.
   * B_ak: fraction of weight at the θαk bound.
   * B_int: E_i bias against GLEAM.
   * B_wp: ET anomaly NSE against FLUXCOM **and** GLEAM, both used for evaluation only.

   Changes that pass rule 1 but do not improve their target are not adopted.
3. **Choice between B_n1 and B_gw1.** If both pass, B_n1 is preferred (simpler, as in B26, one bucket per basin), unless B_gw1 is better on paired NSE with p < 0.05.
4. **B2.** B2 combines the adopted changes and is trained with 3 seeds on the official split. It must pass rule 1 against B as a combination.
5. **Blocked cross-validation.** B and B2 are each trained on 3 folds × 2 seeds (`data.CV_BLOCKS`: WY1997–2002, 2003–2008, 2009–2014; train on two blocks, evaluate on the third). The fold test blocks are pooled into an 18-year out-of-sample series. B2 replaces B only if it passes rule 1 on this pooled out-of-sample record as well.
6. **Invariants.** B2 must keep exact operators, closure to round-off, non-negative states and complete gradients (`tests_physics.py`, `gradient_audit.py`). No deep vadose reservoir and no groundwater uptake are added (reserved by the task).

### Round-1 outcome and round 2 (rule fixed before the round-2 runs)

Round 1 outcome under the rules above: **no single change is adopted.**
* B_n1, B_gw1, B_int and B_wp fail rule 1.
* B_ak passes rule 2: weight at the θαk bound falls from 0.61–0.72 to 0.00–0.01, and recession errors are significantly smaller. It fails rule 1 only through the seed-mean of median KGE (0.709 vs 0.730). Its paired NSE and KGE differences are −0.002 (p = 0.25) and 0.000 (p = 0.66).
* B itself was cross-validated as planned (pooled out-of-sample NSE 0.69).

Round 2 (exploratory, motivated by round 1):
* B_ak is retrained in the same blocked cross-validation as B (3 folds × 2 seeds, new trainings).
* It is adopted as B2 only if, on the pooled 18-year out-of-sample record:
  * it passes rule 1 against B (seed-mean of median NSE and KGE within 0.01 of B's, and no significant paired NSE loss); and
  * its paired recession errors (|k_low| and |b|) are not worse.
* Otherwise B remains the baseline.
* Because B_ak was chosen after seeing round-1 test-period results, any adoption is reported as post hoc.

**Round 2 outcome.** B_ak passes on the pooled out-of-sample record:
* NSE 0.682 vs 0.690, paired −0.0004 (p = 0.86).
* KGE 0.765 vs 0.769.
* Recession errors are significantly smaller, and log-flow NSE is +0.028 (p = 10⁻⁴).

It is adopted, post hoc, as **B2** (`configs/experiments/B2.yaml`, identical to B_ak apart from the name). B2's official-split results are the runs `B_ak_s1–3`; its cross-validation runs are `results/echo2/cv/B_ak_f*_s*`. Details are in RESULTS.md §11.

## 5. Stage 3: B2 on all 671 CAMELS basins (protocol fixed before launch)

The 671-basin training was launched at the user's request (2026-12-21), after review of the 32-basin results.

* **Model.** B2 (`configs/experiments/B2_671.yaml`), with physics and parameter ranges identical to B2/B_ak.
* **Data.** `data_cache/camels671` is built with the same `data_build.py` pipeline as the 32-basin cache, from `basin_sets/camels671_ids.txt` (all CAMELS basins; none excluded).
* **Periods and loss.** As in §2: spin-up 1995–2001, test WY2002–2005, training WY2006–2014, `RmseLossComb(0.25)`, cached-state protocol, final checkpoint evaluated.
* **Budget.**
  * Batch 100 basins × 60 updates per epoch × 100 epochs = 6000 updates.
  * Each basin is sampled about 894 times, against about 900 in the 32-basin protocol (16 × 18 × 100 / 32). The per-basin budget is therefore kept; only the batch size changes (100, as in dPL CAMELS studies, instead of 16).
* **Seeds.** 3 seeds, one CPU thread each (about 1 s per update).
* **Evaluation.** `echo2.evaluate --cache data_cache/camels671`, with the same metrics as the 32-basin runs, plus `echo2.figures671`:
  * NSE/KGE maps and CDFs;
  * ET scatter plots against FLUXCOM, GLEAM and P − Q.

  Results are reported with the RESULTS.md conventions.
* **Caveat.** There is no spatial hold-out (all 671 basins are trained). The test is temporal only, as for the 32-basin experiments.
