# EcoHydroGrad v1 audit against Blougouras et al. (2026)

Reference: Blougouras, G., et al. (2026). *Spatiotemporal dynamics of active root zone storage revealed from hybrid machine learning.* Water Resources Research, doi:10.1029/2025WR042803 ("B26"), and its Supporting Information ("S").

Baseline: repository `pooniahemant/diff_hydro`, `main` at `88c1cfe`, tagged locally as `echo-v1-baseline`. The audited model is `MultiInv_DynamicSimHydModelSix_Physical_ClosedSnowaSrzSIMHYDSimple` (ECHO_model/echo_model/rnn.py:822). Its process module is `DynamicSimHydModelFiveDifferentiableClosedSnowaSrzSIMHYDSimple` (rnn.py:191). Line numbers refer to `echo_model/rnn.py` at that commit. The baseline code is not modified on the `echo2-blougouras-physics` branch; all new code is in `ECHO_model/echo2/`.

## 1. Equation-by-equation comparison

| # | Process | B26 (published) | EcoHydroGrad v1 (code) | Finding | EcoHydroGrad v2 (`echo2/physics.py`) |
|---|---|---|---|---|---|
| 1 | Snow | Eqs. S1–S3: linear rain/snow ramp between θTsnow and θTrain, degree-day melt θfmt above 0 °C, no liquid storage | HBV routine: sigmoid rain fraction (gain 5), TT, CFMAX × dynamic multiplier, refreezing CFR, holding capacity CWH (rnn.py:368–384) | Richer than B26. States are updated with the smooth `_pos`, so the snow balance does not close exactly. CFMAX is modulated by a dynamic network for snow basins (frac_snow > 0.05). | HBV kept (not a B26 priority). No dynamic multiplier. Every state is updated by its own balance (`snow_step`). |
| 2 | Interception | Not separated; P_L = rain + melt, ET from net radiation | `INT = min(INSC, min(E0, PL))` with PL = rain + snow release; demand `POT = E0 − INT` (rnn.py:386–388) | Snow release is intercepted as if it were rain. | Rainfall only: `E_int = min(INSC or C_INT·LAI_t, rain, E_pot)`. Soil demand is `E_pot − E_int`, so energy is not counted twice (`eco_step`). |
| 3 | Partitioning α (Eq. 3) | α^t = (1 − S^{t−1})^θαk, θαk ∈ [0.1, 10] (published). The preprint used θαb·(1 − S)^θαk. | Preprint form, θab ∈ [0.5, 1], θak ∈ [1, 10] (rnn.py:395) | Uses the superseded preprint equation and ranges. | Published form, AK ∈ [0.1, 10]. A floor of 1e-3 on (1 − S) avoids 0^k gradients. The preprint form remains available (`alpha_form: preprint`). |
| 4 | Capacity θcap (Eq. 4) | θcap = θcapb · LAI/(LAI+3) · (2.5 − σ(Slope_z)), θcapb ∈ [0, 1000] mm, LAI = mean LAI | θcap = 10 + u·1490 mm learned directly (rnn.py:213) | No vegetation or topographic constraint. Mean LAI is never used. | Eq. 4 with mean LAI over 1995–2014 (NOAA CDR) and slope z-scored over the 671 CAMELS basins. The direct form is ablation B_direct. |
| 5 | Sequencing (Text S2) | α from the previous-step S; add P_eff → S̃; ET from S̃/θcap; subtract ET | α from Smoist0 (correct). ET stress also from Smoist0, the start-of-step state rather than S̃ (rnn.py:400). Overflow above θcap after ET (rnn.py:404). | ET stress lags the input by one step. | Text S2 order. Excess above θcap spills *before* ET, so S ≤ θcap is admissible at every point. B26 does not impose this bound, and in the reference code S_a can exceed θcap. |
| 6 | ET (Eq. 5) | ET = Rn/λ · θefmax · g(S; θwp) · h(LAI_t; θveg). g is logistic with g(θwp) = 0.99 and g(0) = 0.01; h = 1 − θveg(1 − LAI_n)². θefmax ∈ [0.1, 1], θwp ∈ [0.01, 0.99], θveg ∈ [0.05, 0.95]. | ET = (PET_Harg − INT) · θefmax · min(S/θwp, 1) · LAI_scalar, θefmax ∈ [0.5, 1], θwp ∈ [0.3, 0.9] (rnn.py:400–401). LAI_scalar = 0.25 + 0.75·min(LAI/5, 1) only if a 6th input column exists. | The standalone pipeline passes 5 columns, so **LAI never enters ET**. Linear stress, narrower ranges, Hargreaves demand. | Logistic g, h(LAI_t) (C, D), demand Rn/λ (C, D) or Hargreaves PET (B, C_pet), Table 1 ranges. |
| 7 | Inaccessible input (S4–S8) | Fast store: Q_f = (S_f + I)·θkf; perc = min(θperc, S_f + I − Q_f). Slow store: Q_s = (S_s + perc)·θks. θkf ∈ [0.05, 0.95], θperc ∈ [0.1, 20] mm d⁻¹, θks ∈ [1e-4, 0.1] d⁻¹. | (P_inacc + overflow) split by a static SUB/CRAK softmax plus dynamic logits into surface runoff and interflow, both leaving immediately (no store), and recharge. Recharge feeds a linear GW store with K ∈ [0.003, 0.3] d⁻¹ (rnn.py:404–420). | No fast store. The slowest e-folding time is 333 d, so multi-year groundwater memory cannot be represented. | S4–S8 with KS mapped log-uniformly to [1e-4, 0.1] d⁻¹ (e-folding 10 d to 27 yr). The v1 split remains as `inaccessible: echo_partition`. |
| 8 | Routing (S9) | Triangular kernel, θmaxbas ∈ [1, 5] d, **centred**: it uses future runoff | Gamma unit hydrograph, 15 d, causal, one per component (rnn.py:635) | v1 is physically preferable (causal). | v1 gamma UH kept. Routing runs over the whole sequence, and water in transit is reported. |
| 9 | Mass conservation | Bucket equations | Smooth `_pos`/`_min` (ε = 1e-4) applied to the states themselves (rnn.py:348–351, 374–383, 404–420), e.g. `SA0 = min(pos(SA), θcap)` | Each step can create or destroy up to about ε/2 per store; see results for the size of the residual. | `exact` mode: clamp/min with balance-based updates; closure to 1e-13 mm (tests). `smooth` mode is kept for comparison (B_smooth). |
| 10 | Dynamic parameters | None (static MLP only) | LSTM `lstmdyn` + `lgAttr` (rnn.py:937–939): output passed as `lg_dyn_seq` but **never read** by the process module. dynHead outputs: `sq` (diagnostic and regulariser only), `etgam` (unused), `partition` (used), `cfmax` (used). | LSTM and lgAttr get exactly zero gradient. See section 2. | None. Every network output is a physical parameter, a routing parameter or a mixture weight. |
| 11 | Regularisation | None reported | Storage drift Σ\|S_end − S_init\| / ΣP with weight 1e-3 (rnn.py:505, 1009), plus amplitude, smoothness and partition-entropy terms on the dynamic head | The drift term penalises storage trends inside every 1-year window. It acts against multi-year depletion and recovery. | Off by default. Ablation B_drift switches it on. |
| 12 | Training target / loss | Σ(1 − R²) over daily Q, ET and SWE and monthly TWSA; Adam 1e-2; early stopping | RmseLossComb(α = 0.25) on Q; Adadelta lr = 1 | – | Q loss unchanged for A–D. D adds monthly ET and TWSA anomaly terms (see EXPERIMENTS.md). |
| 13 | Forcing | Caravan ERA5-Land P, T, net radiation; GIMMS LAI4g | Daymet P, T; Hargreaves PET | – | Daymet P, T; Hargreaves PET; Rn = FAO-56 from Daymet, adjusted to ERA5-Land monthly means (approximation A-1, DATA.md); NOAA CDR LAI. |

## 2. Trainable quantities without effect (gradient audit)

`python -m echo2.gradient_audit` builds the original v1 network with the `scripts/run_train.py` flags and `inittime = 365`. It back-propagates the v1 discharge loss and the v1 auxiliary loss separately on one batch. Results are in `results/echo2/tests/gradient_audit.json` and `fig11_gradient_audit`.

| v1 quantity | Gradient from Q loss | Gradient from auxiliary loss | Conclusion |
|---|---|---|---|
| `lstmdyn` (LSTM, 36 100 weights), `lgAttr` (144) | 0 | 0 | Computed every forward pass, never used: 70 % of v1's 51 860 trainable weights. The "LSTM dynamic parameters" do **not** enter the physics. |
| static θ column 1 `COEF` | 0 | 0 | Diagnostic only |
| static θ column 2 `SQ` | 0 | 0 | Enters only the diagnostic `SQ_t` |
| static θ column 3 `SMSC_legacy` | 0 | 0 | Unused |
| static θ columns 7 and 12 | 0 | 0 | Never read by `_expand_simple` |
| dynHead output `sq` | 0 | > 0 | Trained only to keep its multiplier near 1 (amplitude/smoothness penalties) |
| dynHead output `etgam` | 0 | 0 | Unused |
| dynHead `partition`, `cfmax`; `simhyd_analysis.dynHead` (warm-up copy) | > 0 | > 0 | Active |

So 5 of the 18 static parameter columns, 2 of the 6 dynamic-head outputs and the whole LSTM branch have no effect on simulated discharge. EcoHydroGrad v2 has 10 416 (B) to 10 680 (C, D) trainable weights, and every learned parameter has a non-zero gradient (`gradient_audit.json` → `v2`). Autograd agrees with central finite differences to about 1e-9 relative (`physics_tests.json` → `gradients`).

## 3. Loader defects in the v1 CAMELS pipeline (`echo_model/data.py`)

1. `_read_forcing_file` returns the area from the forcing-file header (m²). `load_camels_dataset` passes it to `_read_streamflow_file` as `area_km2`. Discharge is therefore divided by about 10⁶ too much. For basin 01451800 the mean Q is 1.7e-6 mm/d instead of 1.69 mm/d (verified by running the loader).
2. USGS missing values (−999) are converted to negative discharge and are not masked. There are 2575 such days in the 32 selected basins. The loss masks only non-finite targets.

These defects affect only `--mode camels` in `scripts/run_train.py`, not the demo data. They do not change the published v1 equations. The v2 pipeline (`echo2/data_build.py`) uses `area_gages2` and sets −999 to NaN. The v1 file was left untouched to preserve the baseline.

## 4. Groundwater bounds and memory

* v1: K ∈ [0.003, 0.3] d⁻¹ gives an e-folding time of at most 333 days. Every training window also starts from zero storage after a 365-day warm-up. Slow groundwater can therefore neither be represented nor be learned consistently with the long evaluation run.
* v2: KS ∈ [1e-4, 0.1] d⁻¹ (log-uniform) allows memory of up to about 27 years. Training windows start from cached states of a continuous run (EXPERIMENTS.md §2). The spin-up initialises the slow store at its steady state, GW* = R̄(1 − k_s)/k_s.
* No deep vadose-zone reservoir and no groundwater uptake by vegetation were added, as instructed.

## 5. Observations on the public reference implementation

The code at `github.com/hydroshub/aSrz-hybrid-model` was read but not executed. It differs from the published paper in several respects. This matters for anyone who uses it as ground truth.

* α = 0.05 + 0.95·(1 − S)^k with S clamped to [0.01, 0.99], not Eq. 3.
* The routing kernel is centred, so it is non-causal. θmaxbas enters through a batch maximum and `ceil().long()`, so it has no per-basin effect and no gradient.
* The parameter network has one hidden layer of 16 units with dropout 0.3; the paper describes two layers of 32.
* LAI is normalised per training sequence (1st–99th percentile), so the same LAI maps to different h() values in different windows. EcoHydroGrad v2 normalises per basin over 1995–2014.
* S_a is not bounded by θcap.
