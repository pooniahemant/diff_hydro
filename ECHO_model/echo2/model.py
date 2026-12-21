"""EcoHydroGrad v2 model: static attribute -> parameter network + daily process loop + routing.

Regionalisation follows EcoHydroGrad v1 (one MLP over the 35 CAMELS attributes, nmul
parallel parameter sets mixed with learned weights, per-component gamma
routing).  All physics lives in ``physics.py``.  No neural network output is
created that does not enter the simulation (see the v1 audit).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from echo_model.rnn import UH_conv, UH_gamma  # identical causal routing to EcoHydroGrad v1

def rows_select(state, basins, nmul):
    """Pick the per-row state of given basins (rows are basin-major: basin*nmul + component)."""
    import numpy as np
    idx = (np.asarray(basins)[:, None] * nmul + np.arange(nmul)[None, :]).reshape(-1)
    idx = torch.as_tensor(idx, device=next(iter(state.values())).device)
    return {k: v.index_select(0, idx) for k, v in state.items()}

from .physics import Ops, StepConfig, demand_from_inputs, eco_step

STATE_NAMES = ["SN", "ML", "SA", "SF", "GW"]


@dataclass
class ModelConfig:
    step: StepConfig = field(default_factory=StepConfig)
    ops: str = "exact"
    smooth_eps: float = 1e-4
    capacity_form: str = "eq4"         # "eq4": theta_capb * fveg(LAI_mean) * ftopo(slope_z) (B26 Eq. 4); "direct"
    capb_max: float = 1000.0           # B26 Table 1
    ks_range: tuple = (1e-4, 1e-1)     # B26 Table S1, log-uniform mapping
    nmul: int = 4
    hidden: int = 64
    route_len: int = 15
    drift_weight: float = 0.0          # EcoHydroGrad v1 storage-drift regulariser weight (1e-3 in v1); 0 = off
    ak_range: tuple = (0.1, 10.0)      # theta_alpha_k range (B26 Table 1)
    ak_scale: str = "lin"              # "lin" (B) or "log" (log-uniform mapping)
    wp_range: tuple | None = None      # theta_wp range; None = default of the stress form
    shared: tuple = ()                 # parameters shared by all nmul components of a basin (e.g. KF, PERC, KS)


def build_param_specs(cfg: ModelConfig):
    """(name, low, high, scale) for every learned physical parameter.  All of them enter the physics."""
    s = cfg.step
    specs = [("TT", -2.5, 2.5, "lin"), ("CFMAX", 0.5, 10.0, "lin"), ("CFR", 0.0, 0.1, "lin"), ("CWH", 0.0, 0.2, "lin")]
    if s.interception == "static":
        specs.append(("INSC", 0.5, 5.0, "lin"))
    elif s.interception in ("lai", "lai_mean"):
        specs.append(("C_INT", 0.05, 0.5, "lin"))       # mm per unit LAI (canopy storage ~0.2 mm/LAI)
    if s.alpha_form == "published":
        specs.append(("AK", cfg.ak_range[0], cfg.ak_range[1], cfg.ak_scale))   # B26 Table 1: [0.1, 10]
    else:
        specs += [("AB", 0.5, 1.0, "lin"), ("AK", 1.0, 10.0, "lin")]   # B26 preprint / EcoHydroGrad v1
    if cfg.capacity_form == "eq4":
        specs.append(("CAPB", 0.0, cfg.capb_max, "lin"))
    else:
        specs.append(("CAP", 10.0, 1500.0, "lin"))        # EcoHydroGrad v1 range ("no prior" in B26 Sec. 4.3)
    if s.et_stress == "logistic":
        wp = cfg.wp_range or (0.01, 0.99)                                  # B26 Table 1
        specs += [("EFMAX", 0.1, 1.0, "lin"), ("WP", wp[0], wp[1], "lin")]
    else:
        wp = cfg.wp_range or (0.3, 0.9)                                    # EcoHydroGrad v1
        specs += [("EFMAX", 0.5, 1.0, "lin"), ("WP", wp[0], wp[1], "lin")]
    if s.use_lai_dynamic:
        specs.append(("VEG", 0.05, 0.95, "lin"))
    if s.inaccessible == "fast_slow":
        specs += [("KF", 0.05, 0.95, "lin"), ("PERC", 0.1, 20.0, "lin"), ("KS", cfg.ks_range[0], cfg.ks_range[1], "log")]
    else:
        specs += [("SUB", 0.0, 1.0, "lin"), ("CRAK", 0.0, 1.0, "lin"), ("KS", 0.003, 0.3, "lin")]
    return specs


def scale_param(u, lo, hi, scale):
    if scale == "log":
        return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    return lo + u * (hi - lo)


class EchoV2(nn.Module):
    def __init__(self, cfg: ModelConfig, nattr: int):
        super().__init__()
        self.cfg = cfg
        self.specs = build_param_specs(cfg)
        self.names = [s[0] for s in self.specs]
        self.nfea, self.nmul = len(self.specs), cfg.nmul
        self.ops = Ops(cfg.ops, cfg.smooth_eps)
        H = cfg.hidden
        self.staticFeat = nn.Sequential(nn.Linear(nattr, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        # with nmul = 1 there is no mixture: no weight head (a softmax over one value is constant and would
        # leave trainable weights without any effect on the simulation)
        self.n_wout = self.nmul if self.nmul > 1 else 0
        self.staticOut = nn.Linear(H, self.nfea * self.nmul + 2 * self.nmul + self.n_wout)
        self.compStaticBias = nn.Parameter(torch.linspace(-0.15, 0.15, self.nmul).view(1, 1, self.nmul).repeat(1, self.nfea, 1))
        if self.n_wout:
            self.compWeightBias = nn.Parameter(torch.linspace(-0.2, 0.2, self.nmul))

    # ------------------------------------------------------------------ parameters
    def parameters_from_attributes(self, attrs, lai_mean, slope_z):
        B = attrs.shape[0]
        raw = self.staticOut(self.staticFeat(attrs))
        n0 = self.nfea * self.nmul
        u = torch.sigmoid(raw[:, :n0].view(B, self.nfea, self.nmul) + self.compStaticBias)   # [B, nfea, nmul]
        if self.cfg.shared:   # one value per basin for these parameters (component mean), e.g. a single aquifer
            m = torch.tensor([n in self.cfg.shared for n in self.names], device=u.device).view(1, -1, 1)
            u = torch.where(m, u.mean(-1, keepdim=True).expand_as(u), u)
        rout = torch.sigmoid(raw[:, n0:n0 + 2 * self.nmul]).view(B * self.nmul, 2)
        if self.n_wout:
            wts = F.softmax(raw[:, n0 + 2 * self.nmul:] + self.compWeightBias, dim=-1)       # [B, nmul]
        else:
            wts = torch.ones(B, 1, device=raw.device, dtype=raw.dtype)
        u_rows = u.permute(0, 2, 1).reshape(B * self.nmul, self.nfea)
        p = self.params_from_u(u_rows, lai_mean, slope_z)
        return p, rout, wts, u_rows

    def params_from_u(self, u_rows, lai_mean, slope_z):
        """Map normalised parameters u in [0, 1] (rows = basin*nmul + component) to physical values."""
        p = {}
        for k, (name, lo, hi, scale) in enumerate(self.specs):
            p[name] = scale_param(u_rows[:, k:k + 1], lo, hi, scale)
        lai_rep = lai_mean.repeat_interleave(self.nmul).view(-1, 1)
        slope_rep = slope_z.repeat_interleave(self.nmul).view(-1, 1)
        if self.cfg.step.interception == "lai_mean":            # static capacity from observed mean LAI
            p["INSC"] = p["C_INT"] * lai_rep
        if self.cfg.capacity_form == "eq4":
            fveg = lai_rep / (lai_rep + 3.0)                          # B26 Eq. 4, f_veg
            ftopo = 2.5 - torch.sigmoid(slope_rep)                    # B26 Eq. 4, f_topo
            p["CAP"] = p["CAPB"] * fveg * ftopo
            p["FVEG"], p["FTOPO"] = fveg, ftopo
        if self.cfg.step.inaccessible != "fast_slow":
            sub, crak = p["SUB"], p["CRAK"]
            p["F_SURF"] = torch.clamp(sub, 1e-6, 1.0)
            p["F_REC"] = torch.clamp((1 - sub) * crak, 1e-6, 1.0)
            p["F_INTER"] = torch.clamp((1 - sub) * (1 - crak), 1e-6, 1.0)
        return p

    # ------------------------------------------------------------------ simulation
    def zero_state(self, n_rows, device, dtype=torch.float32):
        return {k: torch.zeros(n_rows, 1, device=device, dtype=dtype) for k in STATE_NAMES}

    def simulate(self, batch, init_state=None, return_diag=False, params=None, warm=0, capture_idx=None):
        """Run the process model.

        batch: dict of [B, T] forcings and [B, F] statics (``Camels32.batch``).
        warm: number of leading steps treated as warm-up (outputs cropped, routing state carried).
        capture_idx: step indices t at which the per-row state at the START of step t is stored
                     (used to build the spin-up state cache).
        Returns a dict of [B, T-warm] outputs (Q routed, ET, TWS, ...), ``final_state`` (per row) and,
        with return_diag, every flux/state.
        """
        P, TEMP = batch["P"], batch["T"]
        B, T = P.shape
        M = self.nmul
        if params is None:
            params = self.parameters_from_attributes(batch["attrs"], batch["lai_mean"], batch["slope_z"])
        p, rout, wts, u_rows = params
        rep = lambda x: x.repeat_interleave(M, dim=0)
        Pr, Tr = rep(P), rep(TEMP)
        E_pot = demand_from_inputs(self.cfg.step, rep(batch["PET"]), rep(batch["RN"]))
        LAI, LAIn = rep(batch["LAI"]), rep(batch["LAIn"])
        state = init_state if init_state is not None else self.zero_state(B * M, P.device, P.dtype)
        S_start = dict(state)
        keep = ["Q", "ET", "recharge"]
        if return_diag:
            keep += ["E_int", "ET_a", "Q_fast", "Q_slow", "P_eff", "P_inacc", "spill", "alpha", "g", "h", "melt",
                     "snowfall", "rain", "snow_release", "s_moist", "E_pot", "PL"]
        hist = {k: [] for k in keep}
        tws = []
        shist = {k: [] for k in STATE_NAMES} if return_diag else {}
        cap = {} if capture_idx is None else {int(t): None for t in capture_idx}
        for t in range(T):
            if t in cap:
                cap[t] = {k: v.detach().clone() for k, v in state.items()}
            fl, state = eco_step(self.ops, self.cfg.step, Pr[:, t:t + 1], Tr[:, t:t + 1], E_pot[:, t:t + 1],
                                 LAI[:, t:t + 1], LAIn[:, t:t + 1], state, p)
            for k in keep:
                hist[k].append(fl[k])
            tws.append(state["SN"] + state["ML"] + state["SA"] + state["SF"] + state["GW"])
            for k in shist:
                shist[k].append(state[k])
        if T in cap:
            cap[T] = {k: v.detach().clone() for k, v in state.items()}
        comp = {k: torch.cat(v, 1) for k, v in hist.items()}                  # [B*M, T]
        comp["TWS"] = torch.cat(tws, 1)
        states = {k: torch.cat(v, 1) for k, v in shist.items()}

        q_routed_comp = self.route(comp["Q"], rout)
        mix = lambda x: (x.view(B, M, -1) * wts.unsqueeze(-1)).sum(1)
        w = slice(warm, T)
        out = {"Q": mix(q_routed_comp)[:, w], "Q_unrouted": mix(comp["Q"])[:, w], "ET": mix(comp["ET"])[:, w],
               "TWS": mix(comp["TWS"])[:, w]}
        out["final_state"] = state
        out["weights"] = wts
        out["recharge_rows_mean"] = comp["recharge"].mean(1, keepdim=True)
        out["captured"] = cap
        aux = torch.zeros((), device=P.device)
        if self.cfg.drift_weight > 0:   # EcoHydroGrad v1 storage-drift regulariser (sum over stores of |dS| / sum P)
            sum_p = torch.clamp(Pr.sum(1, keepdim=True), min=1e-6)
            drift = sum(torch.mean(torch.abs(state[k] - S_start[k]) / sum_p) for k in ["SA", "GW", "SN", "ML"])
            aux = aux + self.cfg.drift_weight * drift
            out["drift_loss"] = drift
        out["aux_loss"] = aux
        if return_diag:
            for k, v in comp.items():
                if k not in ("Q", "ET", "TWS"):
                    out[k] = mix(v)[:, w]
            for k, v in states.items():
                out["S_" + k] = mix(v)[:, w]
            out["Q_routed_full"] = mix(q_routed_comp)
            out["Q_unrouted_full"] = mix(comp["Q"])
            out["params_rows"] = p
            out["u_rows"] = u_rows
            out["route_rows"] = rout
            out["init_storage"] = mix(sum(S_start[k] for k in STATE_NAMES))
        return out

    def route(self, q_comp, rout):
        """Causal gamma unit hydrograph per component (EcoHydroGrad v1 ``_route_q``)."""
        T = q_comp.shape[1]
        L = self.cfg.route_len
        rept = max(T, L)
        a = (rout[:, 0] * 2.9).repeat(rept, 1).unsqueeze(-1)
        b = (rout[:, 1] * 6.5).repeat(rept, 1).unsqueeze(-1)
        UH = UH_gamma(a, b, lenF=L).permute([1, 2, 0])                       # [B*M, 1, L]
        q_in = q_comp.unsqueeze(1)                                            # [B*M, 1, T]
        return UH_conv(q_in, UH).squeeze(1)

    def spinup(self, batch_spin, cycles=2, equilibrium_gw=True):
        """Recycled spin-up from zero storage.  After the first cycle the slow store is set to its
        steady state of Q_slow = k_s (GW + R):  GW* = mean(R) (1 - k_s) / k_s (k_s down to 1e-4 d-1 implies e-folding times of decades,
        which a 6-year cycle cannot reach).  Returns the per-row state at the start of the record."""
        with torch.no_grad():
            params = self.parameters_from_attributes(batch_spin["attrs"], batch_spin["lai_mean"], batch_spin["slope_z"])
            state = None
            for c in range(cycles):
                out = self.simulate(batch_spin, init_state=state, params=params)
                state = out["final_state"]
                if c == 0 and equilibrium_gw and self.cfg.step.inaccessible == "fast_slow":
                    state = dict(state)
                    ks = params[0]["KS"]
                    state["GW"] = out["recharge_rows_mean"] * (1.0 - ks) / ks
        return state

    def config_dict(self):
        d = asdict(self.cfg)
        d["param_specs"] = self.specs
        return d
