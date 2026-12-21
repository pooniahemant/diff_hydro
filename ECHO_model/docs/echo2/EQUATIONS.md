# EcoHydroGrad v2 equations

Code: `echo2/physics.py` (one daily step), `echo2/model.py` (parameter network, mixing, routing, spin-up). All quantities are in mm and mm d⁻¹ unless stated otherwise. t is the day index. "B26" refers to Blougouras et al. (2026, WRR); "S" refers to their Supporting Information.

Each basin is simulated by N = 4 parallel parameter sets ("components"). Their routed discharge, ET and storages are mixed with softmax weights w_m learned from attributes, as in EcoHydroGrad v1. All equations below apply per component.

## 0. Operators

* `exact` (default): pos(x) = max(x, 0), min(a, b) = minimum. Every outflow is bounded by the water available, and every state is updated from its own balance. Fluxes and states are therefore ≥ 0, and mass closes to round-off (about 1e-13 mm in tests).
* `smooth` (EcoHydroGrad v1, ablation B_smooth): pos(x) = ½(x + √(x² + ε²)), ε = 1e-4; min(a, b) = a − pos(a − b). Closure is still exact, because the states are updated from balances. Fluxes and states can, however, be as low as −7.5e-5 mm.

## 1. Snow (EcoHydroGrad v1 HBV, unchanged equations, balance updates)

f_rain = σ(5 (T − TT)); rain = f_rain·P; snowfall = P − rain
SN₁ = SN + snowfall; melt = min(CFMAX·pos(T − TT), SN₁); SN₂ = SN₁ − melt
ML₁ = ML + melt; refr = min(CFR·CFMAX·pos(TT − T), ML₁); ML₂ = ML₁ − refr; SN' = SN₂ + refr
release = min(pos(ML₂ − CWH·SN'), ML₂); ML' = ML₂ − release

*Change from v1:* there is no dynamic CFMAX multiplier, and `pos` is no longer applied to the states. B26 Eqs. S1–S3 use a linear rain/snow ramp and no liquid storage. EcoHydroGrad's HBV form was retained because the snow routine is not the subject of B26.

## 2. Interception (EcoHydroGrad element; not in B26)

I_cap = INSC (B) or C_INT·LAI_t (C, D), or C_INT·mean LAI (stage-2 option `interception: lai_mean`; static capacity from observed mean LAI)
E_int = min(I_cap, rain, E_pot)
P_L = rain − E_int + release (liquid input, B26 §2.1)

*Change:* only rainfall is intercepted (v1 also intercepted snowmelt release). The capacity follows the daily LAI in C and D. E_pot is removed from the soil demand below, so the same energy is not used twice.

## 3. Accessible root-zone storage (B26 Eqs. 1, 3, 4; Text S2 sequencing)

Capacity (Eq. 4), static per basin and component:
θcap = θcapb · f_veg(LAI_mean) · f_topo(Slope_z), with f_veg = LAI_mean/(LAI_mean + 3) and f_topo = 2.5 − σ(Slope_z), θcapb ∈ [0, 1000] mm.
LAI_mean is the 1995–2014 basin-mean NOAA CDR LAI. Slope_z is the CAMELS `slope_mean` z-scored over all 671 basins.
(Ablation B_direct: θcap ∈ [10, 1500] mm learned directly.)

Step order (Text S2):
1. S^{t−1} = clamp(S_a^{t−1}/θcap, 0, 1)
2. α^t = max(1 − S^{t−1}, 10⁻³)^θαk, θαk ∈ [0.1, 10] (Eq. 3, published form)
3. P_eff = α·P_L; P_inacc = (1 − α)·P_L
4. S̃ = S_a^{t−1} + P_eff; spill = pos(S̃ − θcap); S̃ ← S̃ − spill
5. ET_a = min(pos(E_pot − E_int)·θefmax·g(S̃/θcap)·h(LAI_t), S̃) (Eq. 5)
6. S_a^t = S̃ − ET_a (Eq. 1)

*Changes from v1:*
* α uses the published equation and ranges instead of the preprint's θαb·(1 − S)^θαk.
* θcap follows Eq. 4 instead of being learned directly.
* g is evaluated on S̃ (after input) instead of S^{t−1}.
* The spill happens before ET, so S_a ≤ θcap holds at every point. B26 imposes no such bound (Table 1, "not explicitly imposed"), and their code lets S_a exceed θcap. Spilling before ET is the admissible-bounds choice requested for EcoHydroGrad v2.
* The floor 10⁻³ prevents an infinite derivative of (1 − S)^k at S = 1 for k < 1.

Diagnostics, defined on the mixture S_a (`evaluate.py`):
* realized active storage (Eq. 2): aSrz^t = S_a^t − min_τ S_a^τ over WY2002–2014
* realized capacity: max_t aSrz^t
* storage deficit: θcap − S_a^t
* structural capacity: θcap

## 4. Evapotranspiration (B26 Eq. 5)

E_pot = Rn⁺·0.0864/λ, λ = 2.45 MJ kg⁻¹ (C, D: radiation demand, B26), or E_pot = PET_Hargreaves (A, B, C_pet).
g(s; θwp) = σ(k (s − θwp/2)), k = 2 ln 99 / θwp, so g(0) = 0.01 and g(θwp) = 0.99. θwp ∈ [0.01, 0.99]. (A_v2: v1 linear g = min(s/θwp, 1), θwp ∈ [0.3, 0.9].)
h(LAI_t) = 1 − θveg (1 − LAI_n,t)², θveg ∈ [0.05, 0.95]. LAI_n is the basin's daily LAI scaled to [0, 1] between its 1st and 99th percentiles over 1995–2014; h = 1 in A and B.
θefmax ∈ [0.1, 1.0] (v1: [0.5, 1.0]).
ET = E_int + ET_a.

**Approximation A-1 (net radiation).** Daily ERA5-Land net radiation (Caravan) is not available locally. Rn is computed with FAO-56 from Daymet shortwave, day length, T_max, T_min and vapour pressure (albedo 0.23). It is then shifted additively, month by month, so that its monthly mean equals ERA5-Land monthly net radiation. This keeps the monthly energy budget of B26 but replaces ERA5-Land's daily variability by Daymet's. Before the adjustment, FAO-56 − ERA5-Land differs by +10.6 W m⁻² in DJF and −12.7 W m⁻² in JJA (r = 0.71–0.96). Negative Rn gives zero demand.

**Mean vs dynamic LAI.** Mean LAI enters only θcap (Eq. 4, the regionalisation of structural storage). Daily LAI enters only h() and the interception capacity (water use). The two roles are not mixed.

## 5. Ecosystem-inaccessible water (B26 Eqs. S4–S8)

I = P_inacc + spill
S_f' = S_f + I; Q_f = θkf·S_f'; perc = min(θperc, S_f' − Q_f); S_f ← S_f' − Q_f − perc
S_s' = S_s + perc; Q_s = θks·S_s'; S_s ← S_s' − Q_s
Q = Q_f + Q_s

θkf ∈ [0.05, 0.95] d⁻¹, θperc ∈ [0.1, 20] mm d⁻¹, θks ∈ [10⁻⁴, 10⁻¹] d⁻¹. θks is mapped log-uniformly: θks = exp(ln 10⁻⁴ + u (ln 10⁻¹ − ln 10⁻⁴)), so e-folding times between 10 days and about 27 years are equally reachable.

*Change from v1:* v1 sent I immediately to surface runoff and interflow (no store), and to recharge with K ∈ [0.003, 0.3] d⁻¹ (at most 333 days). It added dynamic partition logits from a per-step network. The v1 form remains as `inaccessible: echo_partition` (A_v2).

## 6. Routing (EcoHydroGrad v1, unchanged)

Gamma unit hydrograph of 15 days per component, with a = 2.9·u_a and b = 6.5·u_b, normalised to unit sum and applied causally. B26 Eq. S9 uses a centred triangular kernel, which draws on future runoff; it was not adopted. In v2, routing runs over the warm-up and the main period together. The water in transit at the end of the record, Σ Q_unrouted − Σ Q_routed, is reported as a storage term in the routed closure.

## 7. Water balance identities checked

Unrouted, per component and day (exact to round-off):
P − (E_int + ET_a) − (Q_f + Q_s) − Δ(SN + ML + S_a + S_f + S_s) = 0

Routed, over the record:
ΣP − ΣET − ΣQ_routed − ΔS − S_transit,end = 0

Total storage TWS = SN + ML + S_a + S_f + S_s (channel transit excluded). Monthly anomalies relative to 2004–2009 are compared with GRACE.

## 7b. Stage-2 options (EXPERIMENTS.md §4)

These options are off by default. With them off, B is reproduced exactly.
* `ak_range`, `ak_scale`: range and mapping of θαk. B: linear on [0.1, 10] (B26 Table 1). B_ak: log-uniform on [0.01, 10]. The equations are unchanged; only the admissible range and the prior density in the network's output space change.
* `wp_range`: range of θwp. B: [0.01, 0.99] (B26 Table 1). B_wp: [0.3, 0.7], the FAO-56 depletion fraction p = 0.3–0.7. Here θwp = 1 − p, because g(θwp) = 0.99 marks the stress onset.
* `shared`: parameters given one value per basin (the component mean of the network outputs). With `shared: [KF, PERC, KS]` (B_gw1), the four linear fast/slow store pairs are equivalent to one aquifer fed by the weighted recharge of four root-zone patches.
* `nmul: 1` (B_n1): one parameter set per basin, as in B26. The mixture-weight head is then removed, because a softmax over one value is constant and its weights would have no effect.

## 8. Spin-up and initial states

* Spin-up forcing is 1995-10-01 to 2001-09-30, recycled twice from zero storage.
* After the first cycle, S_s is set to its steady state S_s* = R̄(1 − θks)/θks, where R̄ is the mean percolation of that cycle.
* The state at the end of the second cycle starts the continuous run on 1995-10-01.
* The same procedure produces the state cache used in training (EXPERIMENTS.md).
