"""Experiment A: EcoHydroGrad v1 with unchanged physics, run under the common v2 protocol.

The wrapped network is ``echo_model.rnn.MultiInv_DynamicSimHydModelSix_Physical_ClosedSnowaSrzSIMHYDSimple``
built with the flags of ``scripts/run_train.py``.  Its process module, parameter
ranges, smooth operators, dynamic head, regularisers (incl. storage drift,
weight 1e-3) and routing are used as they are.  This adapter only
(i) accepts an explicit initial state, so the spin-up state cache of the common
protocol can be used, and (ii) skips the LSTM branch, whose output never enters
the physics (verified by ``gradient_audit.py``: zero gradient on all LSTM weights).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from echo_model.rnn import MultiInv_DynamicSimHydModelSix_Physical_ClosedSnowaSrzSIMHYDSimple as V1Net

V1_STATE = ["SA", "GW", "SN", "ML"]


def build_v1_net(nattr=35, hidden=64, nmul=4):
    return V1Net(
        ninv=4 + nattr, nmul=nmul, nattr=nattr, hiddeninv=hidden, inittime=0, routOpt=True, comprout=False,
        compwts=True, lgdyn=True, lgdynweight=0.6, dynamic_sq=True, dynamic_etgam=True, dynamic_partition=True,
        dynamic_cfmax_snow=True, dynamic_routing_scale=False, component_routing=True,
    )


class V1Adapter(nn.Module):
    def __init__(self, nattr=35, hidden=64, nmul=4):
        super().__init__()
        self.net = build_v1_net(nattr, hidden, nmul)
        self.nmul = nmul

    def zero_state(self, n_rows, device, dtype=torch.float32):
        return {k: torch.zeros(n_rows, 1, device=device, dtype=dtype) for k in V1_STATE}

    def static(self, attrs):
        n = self.net
        B = attrs.shape[0]
        s0 = n.staticOut(n.staticFeat(attrs))
        c = n.nstaticpm
        theta = torch.sigmoid(s0[:, :c].view(B, n.nfea, n.nmul) + n.compStaticBias)
        theta = theta.permute(0, 2, 1).contiguous().view(B * n.nmul, n.nfea)
        rout = torch.sigmoid(s0[:, c:c + n.nroutpm]).view(B * n.nmul, 2)
        wts = F.softmax(s0[:, c + n.nroutpm:c + n.nroutpm + n.nwtspm] + n.compWeightBias, dim=-1)
        n._last_wts = wts
        return theta, rout, wts

    def simulate(self, batch, init_state=None, return_diag=False, warm=0, capture_idx=None, params=None, need_et=True):
        n, M = self.net, self.nmul
        P = batch["P"]
        B, T = P.shape
        theta, rout, wts = self.static(batch["attrs"]) if params is None else params
        x = torch.stack([P, batch["T"], batch["PET"], batch["sin"], batch["cos"]], -1)      # [B, T, 5]
        x_bt = x.repeat_interleave(M, dim=0)
        snow = torch.clamp(batch["frac_snow"], 0.0, 1.0).repeat_interleave(M).view(-1, 1)
        init = None if init_state is None else torch.cat([init_state[k] for k in V1_STATE], 1)
        if warm > 0:
            _, init = n.simhyd_analysis(x_bt[:, :warm], theta, initial_state=init, lg_dyn_seq=None,
                                        lg_dyn_weight=n.lgdynweight, snow_frac_raw=snow, return_final_state=True)
        need_diag = return_diag or capture_idx is not None or need_et   # ET/TWS only exist as v1 diagnostics
        res = n.simhyd(x_bt[:, warm:], theta, initial_state=init, lg_dyn_seq=None, lg_dyn_weight=n.lgdynweight,
                       snow_frac_raw=snow, return_diagnostics=need_diag, return_final_state=True,
                       return_regularization=True)
        if need_diag:
            q_seq, diag, fstate, reg = res
        else:
            (q_seq, fstate, reg), diag = res, None
        Tm = T - warm
        q_comp = torch.clamp(q_seq, min=0.0)                                   # [B*M, Tm, 1]
        q_routed = n._route_q(q_comp.permute(1, 0, 2), rout)[:, :, 0].t()      # [B*M, Tm]
        mix = lambda v: (v.reshape(B, M, -1) * wts.unsqueeze(-1)).sum(1)
        aux = (n.reg_amp_w * reg["dynamic_amplitude_loss"] + n.reg_smooth_w * reg["dynamic_smoothness_loss"]
               + n.reg_part_w * reg["partition_entropy_loss"] + n.reg_amp_w * reg["storage_drift_loss"])
        out = {"Q": torch.clamp(mix(q_routed), min=0.0), "Q_unrouted": mix(q_comp[:, :, 0]), "aux_loss": aux,
               "weights": wts, "final_state": {k: fstate[:, i:i + 1] for i, k in enumerate(V1_STATE)}}
        if diag is not None:
            out["ET"] = mix((diag["actual_ET"] + diag["interception_evaporation"])[:, :, 0])
            out["TWS"] = mix((diag["Sa"] + diag["GW"] + diag["SNOWPACK"] + diag["MELTWATER"])[:, :, 0])
        cap = {}
        if capture_idx is not None:
            prev = {"SA": "Sa_prev", "GW": "GW_prev", "SN": "SNOWPACK_prev", "ML": "MELTWATER_prev"}
            for t in capture_idx:
                t = int(t) - warm
                if 0 <= t < Tm:
                    cap[t + warm] = {k: diag[v][:, t, :].detach().clone() for k, v in prev.items()}
                elif t == Tm:
                    cap[t + warm] = {k: v.detach().clone() for k, v in out["final_state"].items()}
        out["captured"] = cap
        if return_diag:
            names = {"E_int": "interception_evaporation", "ET_a": "actual_ET", "alpha": "alpha", "P_eff": "P_accessible",
                     "P_inacc": "P_inaccessible", "spill": "Sa_overflow", "recharge": "recharge_to_groundwater",
                     "Q_slow": "baseflow", "melt": "snowmelt", "snowfall": "snowfall", "rain": "rainfall",
                     "snow_release": "snow_release", "s_moist": "Smoist", "PL": "PL", "S_SA": "Sa", "S_GW": "GW",
                     "S_SN": "SNOWPACK", "S_ML": "MELTWATER", "process_residual": "process_local_residual",
                     "surface_runoff": "surface_runoff", "interflow": "interflow"}
            for k, v in names.items():
                out[k] = mix(diag[v][:, :, 0])
            out["Q_fast"] = out["surface_runoff"] + out["interflow"]
            out["E_pot"] = batch["PET"][:, warm:]
            out["CAP_rows"] = diag["theta_cap"][:, 0, 0]
            out["route_rows"] = rout
            out["Q_routed_full"] = out["Q"]
            out["Q_unrouted_full"] = out["Q_unrouted"]
        return out

    def spinup(self, batch_spin, cycles=2, equilibrium_gw=False):
        with torch.no_grad():
            params = self.static(batch_spin["attrs"])
            state = None
            for _ in range(cycles):
                state = self.simulate(batch_spin, init_state=state, params=params, need_et=False)["final_state"]
        return state

    def config_dict(self):
        return {"model": "EcoHydroGrad v1 MultiInv_DynamicSimHydModelSix_Physical_ClosedSnowaSrzSIMHYDSimple", "nmul": self.nmul}
