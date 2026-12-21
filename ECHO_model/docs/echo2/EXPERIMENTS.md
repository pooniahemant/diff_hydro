# Experiments on 32 CAMELS basins

All configurations are in `configs/experiments/*.yaml`. Run everything with `scripts/run_echo2_32basins.sh`, or a single experiment with `python -m echo2.train configs/experiments/<name>.yaml --seed <s>`. Add `--smoke` for 2 epochs × 3 iterations. Evaluate with `python -m echo2.evaluate`, then `python -m echo2.figures` and `python -m echo2.sensitivity B_s1 C_s1 D_s1`. Run the tests with `python -m echo2.tests_physics` and `python -m echo2.gradient_audit`.

## 1. Experiments

| Name | Model | What changes relative to the row above / the reference | Seeds |
|---|---|---|---|
| **A** | ECHO v1 network and process module, unchanged (`echo2/baseline_v1.py`) | baseline, common protocol | 1, 2, 3 |
| **B** | ECHO v2 | Corrected B26 equations: Eq. 3 (published α), Eq. 4 (θcap from mean LAI and slope), logistic g, Text S2 order, fast/slow inaccessible stores S4–S8, exact operators. Hargreaves PET demand, static interception, no dynamic parameters, no drift term. | 1, 2, 3 |
| **C_pet** | ECHO v2 | B + dynamic LAI: h(LAI_t) in ET and LAI-scaled interception; demand still Hargreaves PET | 1, 2, 3 |
| **C** | ECHO v2 | C_pet with radiation demand Rn/λ (B26 Eq. 5) | 1, 2, 3 |
| **D** | ECHO v2 | C + multi-output loss: Q + 0.5·ET(FLUXCOM) + 0.25·TWSA(GRACE) | 1, 2, 3 |
| A_zero | ECHO v1 | A with v1's own protocol (zero storage at the start of every warm-up) | 1 |
| A_v2 | ECHO v2 code | v1 equations (preprint α, direct θcap, linear stress, ET before spill, 3-way split, K ∈ [0.003, 0.3]) with exact operators and no dynamic head or drift term | 1 |
| B_smooth | ECHO v2 | B with v1 smooth operators | 1 |
| B_direct | ECHO v2 | B with θcap learned directly in [10, 1500] mm (no Eq. 4 prior) | 1 |
| B_drift | ECHO v2 | B + v1 storage-drift regulariser (weight 1e-3) | 1 |
| B_zero | ECHO v2 | B with zero storage at the start of every warm-up | 1 |
| B_drift_strong | ECHO v2 | B + drift regulariser at weight 1.0 (1000 × v1), to test whether drift penalties suppress memory | 1 |
| D_et | ECHO v2 | D without the TWSA term (Q + ET) | 1 |
| D_tws | ECHO v2 | D without the ET term (Q + TWSA) | 1 |

The C_pet/C split, B_drift_strong and D_et/D_tws were added after the first results (D's discharge degradation and the drift question) to isolate causes; they use the same protocol.

The C_pet/C split is an addition to the requested A–D sequence. It separates the effect of dynamic LAI from the effect of changing the demand from Hargreaves PET to Rn/λ.

SWE is not a target in D: no usable SWE data exist locally (DATA.md). The 671-basin runs were not launched, as instructed.

## 2. Common protocol (identical for all experiments)

* **Data.** The same 32 basins, Daymet forcing, attributes (35 CAMELS attributes z-scored over 671 basins) and discharge.
* **Periods.** Spin-up 1995-10-01 … 2001-09-30 (forcing only). Test WY2002–2005 (2001-10-01 … 2005-09-30). Training WY2006–2014 (2005-10-01 … 2014-09-30). The test period is never used for training, early stopping or model selection; the final checkpoint is evaluated.
* **Budget.** 100 epochs × 18 iterations × 16 basins, i.e. 1800 updates. Each update uses a 365-day target window that starts on the first of a month, preceded by a 365-day warm-up; both lie inside the training period. Adadelta (lr = 1, ρ = 0.9) as in ECHO v1. One CPU thread per run.
* **Initial states (`init: cache`).** The state at the start of each warm-up is taken from a cache. The cache is built from a gradient-free continuous run over 1995-10-01 … 2014-09-30, which starts from the recycled spin-up (EQUATIONS.md §8), and is refreshed every 5 epochs with the current parameters. This makes the slow stores in training consistent with the evaluation run. ECHO v1 started every warm-up from zero storage (A_zero, B_zero). For A, the same cache is built with v1's own process module; the v1 warm-up still runs through v1's separate `simhyd_analysis` module, as in v1.
* **Discharge loss.** ECHO v1 `RmseLossComb(α = 0.25)`: 0.75·RMSE(Q) + 0.25·RMSE(log10(√Q + 0.1)), with NaN observations masked. The v1 auxiliary losses (drift and dynamic-head penalties) stay in A.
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

Seeds control the network initialisation (torch), batch sampling (numpy `default_rng(seed)`) and window selection. The data cache, basin list and code are versioned on branch `echo2-blougouras-physics`; the ECHO v1 baseline is tagged `echo-v1-baseline`.
