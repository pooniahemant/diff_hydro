"""EcoHydroGrad v2 process equations (one daily step), written for autograd.

Equation numbers in comments refer to Blougouras et al. (2026, WRR,
doi:10.1029/2025WR042803; "B26") and its Supporting Information ("S").
``docs/equations_echo2.md`` documents every equation and every change relative
to EcoHydroGrad v1.

Two operator modes are provided (``ops``):

* ``"exact"``  - clamp/minimum/relu.  Every outflow is limited by the water
  available, and every state is updated by its own balance equation, so mass is
  conserved to floating-point precision and all states stay >= 0.  Gradients are
  piecewise (sub-gradients at the kinks).
* ``"smooth"`` - EcoHydroGrad v1's smooth approximations pos(x) = (x + sqrt(x^2+eps^2))/2,
  min(a,b) = a - pos(a-b).  States are still updated by balance (so closure is
  exact), but smooth limiters can return tiny negative fluxes (-eps/2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

LN99 = math.log(99.0)
MJ_PER_WM2_DAY = 0.0864
LAMBDA = 2.45  # MJ kg-1


class Ops:
    def __init__(self, mode: str = "exact", eps: float = 1e-4):
        if mode not in ("exact", "smooth"):
            raise ValueError(mode)
        self.mode, self.eps = mode, eps

    def pos(self, x):
        if self.mode == "exact":
            return torch.clamp(x, min=0.0)
        return 0.5 * (x + torch.sqrt(x * x + self.eps ** 2))

    def min(self, a, b):
        if self.mode == "exact":
            return torch.minimum(a, b)
        return a - self.pos(a - b)


@dataclass
class StepConfig:
    alpha_form: str = "published"      # "published": (1-S)^k (B26 Eq. 3); "preprint": b*(1-S)^k (EcoHydroGrad v1)
    et_demand: str = "pet"             # "pet": Hargreaves PET; "rn": Rn/lambda (B26 Eq. 5)
    et_stress: str = "logistic"        # "logistic": B26 g(); "linear": EcoHydroGrad v1 min(S/wp, 1)
    use_lai_dynamic: bool = False      # h(LAI_t) in ET and LAI-scaled interception capacity
    interception: str = "static"       # "static": INSC (EcoHydroGrad); "lai_mean": c_int*mean LAI (static); "lai": c_int*LAI_t; "none"
    inaccessible: str = "fast_slow"    # "fast_slow": S4-S8; "echo_partition": EcoHydroGrad v1 3-way split
    spill_before_et: bool = True       # enforce S_a <= theta_cap before ET (admissible bound)
    rain_snow_gain: float = 5.0
    alpha_floor: float = 1e-3          # lower clamp of (1 - S_moist) inside the power (avoids 0**k gradients)


def logistic_stress(s, wp):
    """B26 g(S; wp): logistic with g(wp) = 0.99 and g(0) = 0.01 (reference code, Fig. S10a)."""
    k = 2.0 * LN99 / wp
    return torch.sigmoid(k * (s - 0.5 * wp))


def snow_step(ops: Ops, P, T, SN, ML, p, gain):
    """HBV snow routine of EcoHydroGrad v1 with balance-based state updates.

    B26 (Eqs. S1-S3) uses a linear rain/snow ramp, melt threshold 0 degC and no
    liquid storage; EcoHydroGrad keeps its richer HBV formulation (not a Blougouras priority).
    """
    frac_rain = torch.sigmoid(gain * (T - p["TT"]))
    rain = P * frac_rain
    snowfall = P - rain
    SN1 = SN + snowfall
    melt = ops.min(p["CFMAX"] * ops.pos(T - p["TT"]), SN1)
    SN2 = SN1 - melt
    ML1 = ML + melt
    refr = ops.min(p["CFR"] * p["CFMAX"] * ops.pos(p["TT"] - T), ML1)
    ML2 = ML1 - refr
    SN3 = SN2 + refr
    release = ops.min(ops.pos(ML2 - p["CWH"] * SN3), ML2)
    ML3 = ML2 - release
    return dict(rain=rain, snowfall=snowfall, melt=melt, refreezing=refr, snow_release=release), SN3, ML3


def eco_step(ops: Ops, cfg: StepConfig, P, T, E_pot, lai_t, lai_n, state, p):
    """One daily step.  Returns (fluxes, new_state).

    state: dict SN, ML, SA, SF, GW (mm).  p: dict of parameters, shape [N, 1].
    E_pot: energy/atmospheric demand (mm d-1), already >= 0.
    """
    fl, SN, ML = snow_step(ops, P, T, state["SN"], state["ML"], p, cfg.rain_snow_gain)

    # ---- canopy interception of rainfall (EcoHydroGrad element; not in B26).  Uses the same
    #      demand as ET, and ET demand is reduced by it: no double counting of energy.
    if cfg.interception == "none":
        insc = torch.zeros_like(P)
    elif cfg.interception == "lai":
        insc = p["C_INT"] * lai_t
    else:                                                  # "static" or "lai_mean" (INSC set in the model)
        insc = p["INSC"] * torch.ones_like(P)
    E_int = ops.min(ops.min(insc, fl["rain"]), E_pot)
    PL = fl["rain"] - E_int + fl["snow_release"]          # liquid input P_L (B26 Sec. 2.1)

    # ---- partitioning fraction from the previous-step relative storage (B26 Eq. 3, Text S2 step 4)
    cap = p["CAP"]
    SA0 = state["SA"]
    s_prev = torch.clamp(SA0 / torch.clamp(cap, min=1.0), 0.0, 1.0)
    base = torch.clamp(1.0 - s_prev, min=cfg.alpha_floor)
    alpha = torch.pow(base, p["AK"])
    if cfg.alpha_form == "preprint":
        alpha = p["AB"] * alpha
    P_eff = alpha * PL                                     # ecosystem-accessible input
    P_inacc = PL - P_eff                                   # (1 - alpha) * P_L

    # ---- accessible bucket (B26 Eq. 1, Text S2): add input -> spill above theta_cap -> ET
    SA_tilde = SA0 + P_eff
    if cfg.spill_before_et:
        spill = ops.pos(SA_tilde - cap)
        SA_tilde = SA_tilde - spill
    else:
        spill = torch.zeros_like(SA_tilde)
    s_tilde = torch.clamp(SA_tilde / torch.clamp(cap, min=1.0), 0.0, 1.0)
    if cfg.et_stress == "logistic":
        g = logistic_stress(s_tilde, p["WP"])
    else:
        g = torch.clamp(s_tilde / torch.clamp(p["WP"], min=1e-6), 0.0, 1.0)
    h = 1.0 - p["VEG"] * (1.0 - lai_n) ** 2 if cfg.use_lai_dynamic else torch.ones_like(P)
    demand_soil = ops.pos(E_pot - E_int)
    ET_pot_a = demand_soil * p["EFMAX"] * g * h            # B26 Eq. 5 (with interception removed from demand)
    ET_a = ops.min(ET_pot_a, SA_tilde)
    SA1 = SA_tilde - ET_a

    if not cfg.spill_before_et:                          # EcoHydroGrad v1 order: ET first, overflow after
        spill = ops.pos(SA1 - cap)
        SA1 = SA1 - spill

    # ---- ecosystem-inaccessible bucket
    I = P_inacc + spill
    if cfg.inaccessible == "fast_slow":                   # B26 Eqs. S4-S8
        SF_t = state["SF"] + I
        Q_fast = p["KF"] * SF_t
        perc = ops.min(p["PERC"] * torch.ones_like(SF_t), SF_t - Q_fast)
        SF1 = SF_t - Q_fast - perc
        GW_t = state["GW"] + perc
        Q_slow = p["KS"] * GW_t
        GW1 = GW_t - Q_slow
        recharge = perc
        q_parts = dict(Q_fast=Q_fast, Q_slow=Q_slow, Q_surface=Q_fast, Q_interflow=torch.zeros_like(Q_fast))
    else:                                                 # EcoHydroGrad v1: static 3-way split, no fast store
        f = torch.softmax(torch.cat([torch.log(p["F_SURF"]), torch.log(p["F_INTER"]), torch.log(p["F_REC"])], 1), 1)
        SRUN, IFLOW, recharge = f[:, 0:1] * I, f[:, 1:2] * I, f[:, 2:3] * I
        SF1 = state["SF"]
        GW_t = state["GW"] + recharge
        Q_slow = ops.min(p["KS"] * GW_t, GW_t)
        GW1 = GW_t - Q_slow
        Q_fast = SRUN + IFLOW
        q_parts = dict(Q_fast=Q_fast, Q_slow=Q_slow, Q_surface=SRUN, Q_interflow=IFLOW)
    Q = Q_fast + Q_slow

    new_state = dict(SN=SN, ML=ML, SA=SA1, SF=SF1, GW=GW1)
    fl.update(dict(E_int=E_int, PL=PL, alpha=alpha, P_eff=P_eff, P_inacc=P_inacc, spill=spill, g=g, h=h,
                   ET_a=ET_a, ET=ET_a + E_int, E_pot=E_pot, recharge=recharge, Q=Q, s_moist=s_tilde, **q_parts))
    return fl, new_state


def demand_from_inputs(cfg: StepConfig, pet, rn_wm2):
    if cfg.et_demand == "rn":
        return torch.clamp(rn_wm2, min=0.0) * MJ_PER_WM2_DAY / LAMBDA   # B26 Eq. 5: Rn / lambda
    return torch.clamp(pet, min=0.0)
