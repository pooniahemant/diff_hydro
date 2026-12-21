# EcoHydroGrad v2 – configuration B2: model, inputs, outputs, training and corrected equations

> **Naming.** The public model name is **EcoHydroGrad** (formerly ECHO). The `ECHO_model/` directory, the `echo2` Python package and archived run files keep their old names for backward compatibility.

This file describes the recommended model, **B2**. It is written for presentation, so every section can be turned into one slide.
* Code: `echo2/physics.py` (one daily step) and `echo2/model.py` (parameter network, mixture, routing).
* Configs: `configs/experiments/B2.yaml` (32 basins) and `configs/experiments/B2_671.yaml` (671 basins).
* B26 = Blougouras et al. (2026, *Water Resources Research*, doi 10.1029/2025WR042803); S = its Supporting Information.
* Full derivations: `EQUATIONS.md`. Code audit of EcoHydroGrad v1: `AUDIT.md`. Results: `RESULTS.md` §11–12.

---

## 1. The model in one picture

EcoHydroGrad v2 is a **differentiable hybrid model**:
* a neural network maps static basin attributes to physical parameters;
* a conceptual bucket model, written in PyTorch, turns daily forcing into discharge, ET and storage;
* the whole chain is trained end-to-end on observed discharge.

```mermaid
flowchart LR
  A["35 CAMELS attributes<br/>+ mean LAI, slope"] --> N["MLP 35-64-64<br/>(shared by all basins)"]
  N --> TH["12 parameters x 4 components<br/>+ routing (2 x 4) + mixture weights (4)"]
  F["Daily forcing<br/>P, T, PET"] --> SN["Snow<br/>SN, ML"]
  TH -.-> SN
  SN -->|rain + melt| IN["Interception<br/>E_int"]
  IN -->|P_L| AL{"alpha(S)"}
  AL -->|alpha P_L| RZ["Accessible root zone<br/>S_a <= theta_cap"]
  AL -->|"(1-alpha) P_L"| FS["Fast store S_f"]
  RZ -->|spill| FS
  RZ -->|ET_a| ET(("ET"))
  IN -->|E_int| ET
  FS -->|Q_f| Q["Q = Q_f + Q_s"]
  FS -->|perc| SS["Slow store S_s"]
  SS -->|Q_s| Q
  Q --> R["Gamma unit hydrograph<br/>15 d, causal"] --> M["Softmax mixture<br/>of 4 components"] --> QB(("Q basin"))
```

Each basin is simulated by **N = 4 parallel parameter sets** ("components"). They can be read as four landscape patches. Their routed discharge, ET and storages are averaged with softmax weights w_m learned from the attributes.

---

## 2. Inputs

| Type | Variable | Source | Used for |
|---|---|---|---|
| Daily forcing | P (mm d⁻¹) | Daymet (CAMELS) | snow, all water input |
| | T = (T_max + T_min)/2 (°C) | Daymet | rain/snow split, melt |
| | PET (mm d⁻¹) | Hargreaves, from Daymet (EcoHydroGrad v1 method) | ET demand E_pot |
| Static, to the network | 35 CAMELS attributes: climate (p_mean, pet_mean, p_seasonality, frac_snow, aridity, high/low_prec_freq/dur), topography (elev_mean, slope_mean, area_gages2), vegetation (frac_forest, lai_max, lai_diff, gvf_max, gvf_diff, dom_land_cover(_frac), root_depth_50), soil (soil_depth_pelletier/statsgo, soil_porosity, soil_conductivity, max_water_content, sand/silt/clay_frac), geology (geol_1st/2nd_class, glim fractions, carbonate_rocks_frac, geol_porosity, geol_permeability) | CAMELS v2.0 | parameters, routing, mixture weights |
| Static, to the equations | LAI_mean (m² m⁻²) | NOAA AVHRR LAI CDR, basin mean 1995–2014 | θcap, B26 Eq. 4 |
| | Slope_z | CAMELS slope_mean, z-scored over the 671 basins | θcap, B26 Eq. 4 |
| Training target | Q_obs (mm d⁻¹) | USGS daily discharge (CAMELS); −999 → missing; converted with area_gages2 | loss |
| Evaluation only | ET | FLUXCOM X-BASE (0.5°), GLEAM v4.3a (0.1°), monthly | evaluation, not training |
| | TWS anomaly | GRACE JPL RL06.3 mascons, monthly | evaluation, not training |

* Attributes are z-scored over all 671 basins. Categorical attributes are converted to category codes, and missing values are set to 0.
* Record: 1995-10-01 to 2014-09-30.
  * Spin-up: WY1996–2001.
  * **Test: WY2002–2005.**
  * **Train: WY2006–2014.**
* B2 does **not** use daily LAI, net radiation or SWE. Daily LAI and radiation demand were tested in C and D and did not improve discharge (RESULTS.md §3–4). The local SWE table failed QA and is quarantined.

---

## 3. Parameters

The network output u ∈ (0, 1) is scaled linearly, θ = lo + u (hi − lo), or log-uniformly, θ = exp(ln lo + u (ln hi − ln lo)).

| Symbol (code) | Meaning | Range | Scale |
|---|---|---|---|
| TT | rain/snow and melt threshold temperature | −2.5 … 2.5 °C | lin |
| CFMAX | degree-day melt factor | 0.5 … 10 mm °C⁻¹ d⁻¹ | lin |
| CFR | refreezing coefficient | 0 … 0.1 | lin |
| CWH | liquid water holding capacity of snow | 0 … 0.2 | lin |
| INSC | interception capacity | 0.5 … 5 mm | lin |
| θαk (AK) | shape of the partitioning α | **0.01 … 10** | **log** (B2 change) |
| θcapb (CAPB) | base root-zone capacity | 0 … 1000 mm | lin |
| θefmax (EFMAX) | maximum ET efficiency | 0.1 … 1 | lin |
| θwp (WP) | water-stress onset (relative storage) | 0.01 … 0.99 | lin |
| θkf (KF) | fast-store outflow rate | 0.05 … 0.95 d⁻¹ | lin |
| θperc (PERC) | maximum percolation | 0.1 … 20 mm d⁻¹ | lin |
| θks (KS) | slow-store outflow rate | 10⁻⁴ … 10⁻¹ d⁻¹ (10 d to 27 yr) | log |
| a, b | gamma unit-hydrograph shape and scale | a = 2.9 u_a, b = 6.5 u_b | – |
| w_m | mixture weight of component m | softmax over 4 | – |

Network: 35 → 64 (ReLU) → 64 (ReLU) → 4 × 12 + 2 × 4 + 4 outputs, with 10 416 trainable weights in total. Every output enters the physics, and every weight receives a gradient (`tests/gradient_audit.json`).

---

## 4. Equations of B2 (one daily step, per component)

The order follows B26 Text S2. Operators are exact: pos(x) = max(x, 0). Every state is updated from its own balance.

**4.1 Snow** (HBV, as in EcoHydroGrad v1)

$$f_{rain}=\sigma\big(5\,(T-TT)\big),\quad rain=f_{rain}P,\quad snow=P-rain$$
$$melt=\min\big(CFMAX\cdot pos(T-TT),\ SN+snow\big),\qquad refr=\min\big(CFR\cdot CFMAX\cdot pos(TT-T),\ ML+melt\big)$$
$$release=\min\big(pos(ML'-CWH\cdot SN'),\ ML'\big)$$

**4.2 Interception** (rain only)

$$E_{int}=\min(INSC,\ rain,\ E_{pot}),\qquad P_L = rain - E_{int} + release$$

**4.3 Root-zone capacity** (B26 Eq. 4)

$$\theta_{cap}=\theta_{capb}\cdot\frac{LAI_{mean}}{LAI_{mean}+3}\cdot\big(2.5-\sigma(Slope_z)\big)$$

**4.4 Partitioning of liquid input** (B26 Eq. 3, published form)

$$S^{t-1}=\mathrm{clamp}\!\left(\frac{S_a^{t-1}}{\theta_{cap}},0,1\right),\qquad \alpha^t=\max\!\left(1-S^{t-1},\,10^{-3}\right)^{\theta_{\alpha k}}$$
$$P_{eff}=\alpha P_L,\qquad P_{inacc}=(1-\alpha)P_L$$

**4.5 Accessible root zone** (B26 Eq. 1, spill before ET)

$$\tilde S=S_a^{t-1}+P_{eff},\qquad spill=pos(\tilde S-\theta_{cap}),\qquad \tilde S\leftarrow\tilde S-spill$$

**4.6 Evapotranspiration** (B26 Eq. 5, logistic water stress)

$$g(s)=\frac{1}{1+\exp\!\big(-k\,(s-\theta_{wp}/2)\big)},\quad k=\frac{2\ln 99}{\theta_{wp}}\quad\Rightarrow\ g(0)=0.01,\ g(\theta_{wp})=0.99$$
$$ET_a=\min\!\Big(pos(E_{pot}-E_{int})\cdot\theta_{efmax}\cdot g(\tilde S/\theta_{cap}),\ \tilde S\Big),\qquad S_a^{t}=\tilde S-ET_a$$
$$ET=E_{int}+ET_a$$

**4.7 Ecosystem-inaccessible water** (B26 Eqs. S4–S8)

$$I=P_{inacc}+spill$$
$$S_f'=S_f+I,\quad Q_f=\theta_{kf}S_f',\quad perc=\min(\theta_{perc},\,S_f'-Q_f),\quad S_f\leftarrow S_f'-Q_f-perc$$
$$S_s'=S_s+perc,\quad Q_s=\theta_{ks}S_s',\quad S_s\leftarrow S_s'-Q_s,\qquad Q=Q_f+Q_s$$

**4.8 Routing and mixture**

$$Q^{routed}_m(t)=\sum_{\tau=0}^{14} h_m(\tau)\,Q_m(t-\tau),\quad h_m=\mathrm{Gamma}(a_m,b_m)\ \text{normalised, causal}$$
$$Q_{basin}=\sum_{m=1}^{4} w_m\,Q^{routed}_m,\qquad w=\mathrm{softmax}(\cdot)$$

**4.9 Water balance** (checked, closes to about 1e-13 mm in float64 tests and at most 0.76 mm over 19 years in float32 on 671 basins)

$$P-(E_{int}+ET_a)-(Q_f+Q_s)-\Delta(SN+ML+S_a+S_f+S_s)=0$$

Diagnostics follow B26:
* realized active storage: aSrz^t = S_a^t − min_τ S_a^τ (Eq. 2);
* realized capacity: max_t aSrz;
* storage deficit: θcap − S_a;
* total water storage: TWS = SN + ML + S_a + S_f + S_s.

---

## 5. Corrected equations: EcoHydroGrad v1 → EcoHydroGrad v2 (B2)

| # | Process | EcoHydroGrad v1 (before) | EcoHydroGrad v2 / B2 (now) | Why |
|---|---|---|---|---|
| 1 | Partitioning α | Preprint form α = θαb (1 − S)^θαk, θαb ∈ [0.5, 1], θαk ∈ [1, 10] | Published B26 Eq. 3: α = (1 − S)^θαk. B2 uses θαk ∈ [0.01, 10], log-uniform | The preprint equation was superseded. With θαk ≥ 1, little water could reach the root zone when it was wet. The log range lets the network reach α ≈ 1 (θαk < 0.1); 61–72 % of the weight sat at the old bound (RESULTS §11) |
| 2 | Root-zone capacity | θcap = 10 + 1490 u, free | B26 Eq. 4: θcapb · LAI/(LAI+3) · (2.5 − σ(slope_z)) | Capacity is tied to vegetation and topography; mean LAI was never used in v1 |
| 3 | ET stress | Linear min(S/θwp, 1), θwp ∈ [0.3, 0.9]; evaluated on the start-of-day state | Logistic g (B26 Eq. 5), θwp ∈ [0.01, 0.99]; evaluated on S̃ after input | Published form; the stress no longer lags the input by one day |
| 4 | ET efficiency | θefmax ∈ [0.5, 1] | θefmax ∈ [0.1, 1] | B26 Table 1 range |
| 5 | Step order and bound | Overflow above θcap removed *after* ET | Spill *before* ET, so S_a ≤ θcap at every point | Admissible bound: ET cannot draw on water above capacity |
| 6 | Inaccessible water | P_inacc and overflow split immediately into surface runoff and interflow (no store), plus recharge to one linear store with K ∈ [0.003, 0.3] d⁻¹ (at most 333 d) | Fast store + percolation + slow store (B26 S4–S8), θks log-uniform 10⁻⁴…10⁻¹ d⁻¹ (10 d to 27 yr) | Multi-year groundwater memory became possible; event water is buffered |
| 7 | Interception | Also intercepted snowmelt release | Rain only; soil demand is E_pot − E_int | Snowmelt is not rain; energy is not counted twice |
| 8 | Mass conservation | Smooth pos/min applied to the states (could create or destroy water each step) | Exact clamp/min with balance-based updates | Closure to round-off; no negative states |
| 9 | Dynamic "LSTM" parameters | LSTM and attribute layer (70 % of 51 860 weights) computed but never used by the physics (zero gradient) | Removed. Every network output is a physical parameter, a routing parameter or a mixture weight | Dead weights were mistaken for dynamic parameters |
| 10 | Storage-drift penalty | Σ\|S_end − S_init\|/ΣP, weight 1e-3, in every 1-year window | Off | It penalised real multi-year depletion and recovery |
| 11 | Initial states in training | Zero storage at the start of each 1-year warm-up | States from a cached continuous run from 1995 (after a recycled spin-up), refreshed every 5 epochs | Slow stores need more than 1 year to fill |
| 12 | Discharge data (v1 loader) | Area taken in m² instead of km², so Q was 10⁶ too small; −999 values became negative Q that entered the loss | Area from area_gages2; −999 → NaN, masked in the loss | Data errors, not physics, but they affected every v1 result |
| – | Kept from v1 | HBV snow; Hargreaves PET; gamma unit hydrograph (causal); 4-component mixture; RmseLossComb loss; Adadelta | – | B26's routing kernel is centred and uses future runoff, so it was not adopted |

**Stage 2 (B → B2).** Only the θαk range and scale changed: [0.1, 10] linear became [0.01, 10] log-uniform. It was selected by blocked cross-validation over three 6-year blocks. The out-of-sample results were:
* NSE unchanged (0.690 vs 0.682, p = 0.86);
* log-flow NSE better (0.653 → 0.675, p = 1e-4);
* low-flow bias smaller (+55 → +46 %, p = 9e-4).

Four other candidate fixes were rejected by rules written before training (RESULTS §11.2): one component, one shared aquifer, LAI-based interception, and an FAO-56 water-stress range.

---

## 6. Outputs

`predictions.npz` per run holds daily series [basin × day] from 1995-10-01 to 2014-09-30.

| Key | Meaning |
|---|---|
| Q | routed discharge (mm d⁻¹); the model output compared with USGS |
| ET, E_int, ET_a, E_pot | total ET, interception, root-zone ET, demand |
| S_SN, S_ML, S_SA, S_SF, S_GW | snow, liquid water in snow, root zone S_a, fast store, slow store (mm) |
| TWS | total storage (mm) |
| P_eff, P_inacc, spill, recharge, Q_fast, Q_slow | internal fluxes |
| alpha, g, s_moist | partitioning coefficient, water-stress factor, relative storage S |
| param_* | the 12 parameters plus θcap, f_veg, f_topo per basin and component; weights; routing |

Derived products, written by `echo2/evaluate.py`:
* metrics per basin and period: NSE, KGE, log-NSE, PBIAS, FHV, FLV, low-flow bias, BFI, recession, ET and GRACE skill;
* storage and capacity per basin;
* water-balance closure.

---

## 7. Training

| Item | Setting |
|---|---|
| Loss | RmseLossComb (EcoHydroGrad v1, unchanged): L = 0.75 · RMSE(Q) + 0.25 · RMSE(log₁₀(√Q + 0.1)); missing observations masked |
| Target | daily discharge only; ET and GRACE are evaluation-only |
| Samples | random 365-day target windows starting on a month start, inside WY2006–2014, each preceded by a 365-day warm-up (loss not computed on the warm-up) |
| Initial state | state at the start of the warm-up taken from a gradient-free continuous run from 1995-10-01. Spin-up: WY1996–2001 recycled twice, with the slow store set to steady state after the first cycle. Refreshed every 5 epochs |
| Optimiser | Adadelta, lr = 1.0, ρ = 0.9 |
| Batch / updates | 671 basins: 100 basins × 60 updates per epoch × 100 epochs (6 000 updates). 32 basins: 16 × 18 × 100 |
| Seeds | 3 (1, 2, 3); results are medians over seeds |
| Model selection | none: the final epoch is evaluated; no early stopping, no use of the test period |
| Compute | CPU, one thread per seed; about 65 s per epoch on 671 basins (about 1.9 h per seed) |

Reproduce:

```bash
bash scripts/run_echo2_671.sh
python -m echo2.evaluate --runs results/echo2/runs671 --out results/echo2/eval671 --cache data_cache/camels671
python -m echo2.figures671
```

---

## 8. Headline results on 671 basins (test WY2002–2005; full numbers in RESULTS.md §12)

| | Value |
|---|---|
| NSE / KGE median | 0.684 / 0.713 (seed range 0.681–0.686 NSE) |
| NSE > 0.5 / < 0 | 76 % / 7.6 % of basins |
| NSE by aridity (≤ 0.75 / 0.75–1 / 1–1.5 / > 1.5) | 0.74 / 0.69 / 0.57 / 0.27 |
| Mean annual ET vs P − Q | r = 0.91, bias +26 mm/yr |
| Monthly ET correlation per basin (median) | FLUXCOM 0.91, GLEAM 0.92 |
| GRACE TWSA r (median; not independent per basin) | 0.79 |
| Realized root-zone capacity (median) | 200 mm |

Figures for slides, in `results/echo2/figures671/`:

| File | Content |
|---|---|
| fig671_01_nse_map | spatial NSE, train/test CDF |
| fig671_02_kge_map | spatial KGE, train/test CDF |
| fig671_03_et_corr_map | spatial correlation of monthly ET with FLUXCOM and GLEAM |
| fig671_04_et_scatter | mean annual ET vs FLUXCOM, GLEAM, P − Q; monthly ET |
| fig671_05_hydrographs | typical basins in six climate classes |
| fig671_06_skill_climate | skill vs aridity and snow |
| fig671_07_capacity | root-zone capacity map, vs LAI and aridity |
| fig671_08_budyko | observed vs simulated Budyko space |
| fig671_09_baseflow | BFI, low-flow recession, recession exponent |
| fig671_10_grace | correlation with GRACE TWSA |

**Limitations to state on the slides:**
* Temporal test only, with no ungauged-basin test.
* Weak in arid, flashy basins: the event-runoff mechanism is missing.
* Baseflow recedes too slowly (k_low 0.974 vs 0.939 observed).
* Forcing precipitation undercatch affects about 40 wet Pacific Northwest and Rocky Mountain basins.
* FLUXCOM, GLEAM and GRACE are products, not basin observations.
* The capacity–aridity relation seen on 32 basins does not hold on 671 basins.
