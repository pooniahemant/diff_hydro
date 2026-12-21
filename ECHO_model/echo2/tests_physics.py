"""Numerical and physical tests of the EcoHydroGrad v2 process model (runnable without pytest).

python -m echo2.tests_physics  -> prints a table and writes results/echo2/tests/physics_tests.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .physics import Ops, StepConfig, eco_step

ROOT = Path(__file__).resolve().parents[1]
torch.set_default_dtype(torch.float64)

MID = dict(TT=0.0, CFMAX=3.0, CFR=0.05, CWH=0.1, INSC=1.5, C_INT=0.2, CAP=200.0, AK=2.0, AB=0.9, WP=0.4, VEG=0.5,
           EFMAX=0.8, KF=0.3, PERC=3.0, KS=0.01, F_SURF=0.3, F_INTER=0.4, F_REC=0.3)
STATES = ["SN", "ML", "SA", "SF", "GW"]


def params(n=1, **over):
    return {k: torch.full((n, 1), float(over.get(k, v))) for k, v in MID.items()}


def run(cfg, ops, P, T, E, lai=None, lain=None, state=None, p=None):
    n, nt = P.shape
    p = p or params(n)
    lai = torch.full_like(P, 2.0) if lai is None else lai
    lain = torch.full_like(P, 0.5) if lain is None else lain
    state = state or {k: torch.zeros(n, 1) for k in STATES}
    s0 = {k: v.clone() for k, v in state.items()}
    rec = {k: [] for k in ["ET", "Q", "E_int", "ET_a", "P_eff", "spill", "alpha", "g", "Q_fast", "Q_slow", "recharge",
                           "melt", "snowfall"]}
    srec = {k: [] for k in STATES}
    resid = []
    for t in range(nt):
        before = sum(state[k] for k in STATES)
        fl, state = eco_step(ops, cfg, P[:, t:t + 1], T[:, t:t + 1], E[:, t:t + 1], lai[:, t:t + 1], lain[:, t:t + 1],
                             state, p)
        after = sum(state[k] for k in STATES)
        resid.append(P[:, t:t + 1] - fl["ET"] - fl["Q"] - (after - before))
        for k in rec:
            rec[k].append(fl[k])
        for k in STATES:
            srec[k].append(state[k])
    out = {k: torch.cat(v, 1) for k, v in rec.items()}
    out.update({"S_" + k: torch.cat(v, 1) for k, v in srec.items()})
    out["resid"] = torch.cat(resid, 1)
    out["s0"] = s0
    return out


def summarise(out, cap=200.0):
    fluxes = ["ET", "Q", "E_int", "ET_a", "P_eff", "spill", "Q_fast", "Q_slow", "recharge", "melt"]
    min_flux = min(float(out[k].min()) for k in fluxes)
    min_state = min(float(out["S_" + k].min()) for k in STATES)
    return dict(max_abs_daily_residual=float(out["resid"].abs().max()),
                cumulative_residual=float(out["resid"].sum(1).abs().max()),
                min_flux=min_flux, min_state=min_state, max_SA_minus_cap=float((out["S_SA"] - cap).max()),
                any_nan=bool(any(torch.isnan(v).any() for v in out.values() if torch.is_tensor(v))))


def scenarios():
    nt = 365
    one = lambda v, n=nt: torch.full((1, n), float(v))
    wet = {k: torch.full((1, 1), v) for k, v in dict(SN=0.0, ML=0.0, SA=150.0, SF=20.0, GW=300.0).items()}
    sc = {
        "zero_precipitation": dict(P=one(0), T=one(15), E=one(4), state=wet),
        "zero_storage_zero_input": dict(P=one(0), T=one(15), E=one(4)),
        "extreme_precipitation": dict(P=torch.cat([one(500, 3), one(0, nt - 3)], 1), T=one(15), E=one(2)),
        "snow_accumulation_then_melt": dict(P=torch.cat([one(5, 150), one(0, nt - 150)], 1),
                                            T=torch.cat([one(-10, 150), one(8, nt - 150)], 1), E=one(1)),
        "prolonged_dry_3yr": dict(P=one(0, 3 * nt), T=one(20, 3 * nt), E=one(5, 3 * nt), state=wet),
        "random_forcing": dict(P=torch.distributions.Exponential(0.3).sample((1, nt)) * (torch.rand(1, nt) < 0.4),
                               T=10 + 12 * torch.sin(torch.arange(nt) / 58.0).view(1, -1), E=one(3)),
    }
    return sc


def main():
    torch.manual_seed(0)
    results = {}
    cfgs = {"B": StepConfig(), "C": StepConfig(et_demand="pet", use_lai_dynamic=True, interception="lai"),
            "A_v2": StepConfig(alpha_form="preprint", et_stress="linear", inaccessible="echo_partition", spill_before_et=False)}
    for cname, cfg in cfgs.items():
        for mode in ["exact", "smooth"]:
            for sname, s in scenarios().items():
                out = run(cfg, Ops(mode), s["P"], s["T"], s["E"], state=s.get("state"))
                r = summarise(out)
                if sname == "snow_accumulation_then_melt":
                    r["SWE_day150"] = float(out["S_SN"][0, 149] + out["S_ML"][0, 149])
                    r["SWE_end"] = float(out["S_SN"][0, -1] + out["S_ML"][0, -1])
                    r["snowfall_sum_150"] = float(out["snowfall"][0, :150].sum())
                if sname == "prolonged_dry_3yr":
                    r["SA_end"] = float(out["S_SA"][0, -1])
                    r["GW_end"] = float(out["S_GW"][0, -1])
                    r["Q_end"] = float(out["Q"][0, -1])
                if sname == "extreme_precipitation":
                    r["Q_max"] = float(out["Q"].max())
                    r["spill_sum"] = float(out["spill"].sum())
                results[f"{cname}|{mode}|{sname}"] = r

    # gradient flow through every parameter (double precision, random forcing, exact ops)
    grads = {}
    for cname, cfg in cfgs.items():
        s = scenarios()["random_forcing"]
        p = {k: v.clone().requires_grad_(True) for k, v in params(1).items()}
        lai = 1.5 + torch.sin(torch.arange(365) / 58.0).view(1, -1)
        lain = (lai - lai.min()) / (lai.max() - lai.min())
        out = run(cfg, Ops("exact"), s["P"], s["T"], s["E"], lai=lai, lain=lain, p=p)
        loss = (out["Q"] ** 2).mean() + (out["ET"] ** 2).mean()
        loss.backward()
        grads[cname] = {k: float(v.grad.abs().item()) for k, v in p.items() if v.grad is not None}
        # finite-difference check for a subset
        fd = {}
        for k in ["CAP", "AK", "WP", "EFMAX", "KS", "KF", "PERC", "VEG", "C_INT", "INSC", "AB", "F_REC"]:
            if k not in grads[cname] or grads[cname][k] == 0.0:
                continue
            h = 1e-6 * max(1.0, abs(MID[k]))
            vals = []
            for sgn in (+1, -1):
                pp = {kk: vv.detach().clone() for kk, vv in p.items()}
                pp[k] = pp[k] + sgn * h
                o = run(cfg, Ops("exact"), s["P"], s["T"], s["E"], lai=lai, lain=lain, p=pp)
                vals.append(float((o["Q"] ** 2).mean() + (o["ET"] ** 2).mean()))
            fd[k] = dict(autograd=float(p[k].grad.item()), finite_diff=(vals[0] - vals[1]) / (2 * h))
        grads[cname + "_fd"] = fd
    outdir = ROOT / "results" / "echo2" / "tests"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "physics_tests.json").write_text(json.dumps({"scenarios": results, "gradients": grads}, indent=1))
    hdr = f"{'case':58s} {'max|res|':>9s} {'cum|res|':>9s} {'minflux':>10s} {'minstate':>10s} {'SA-cap':>8s} nan"
    print(hdr)
    for k, r in results.items():
        print(f"{k:58s} {r['max_abs_daily_residual']:9.1e} {r['cumulative_residual']:9.1e} {r['min_flux']:10.2e} "
              f"{r['min_state']:10.2e} {r['max_SA_minus_cap']:8.2f} {r['any_nan']}  "
              + " ".join(f"{kk}={vv:.3g}" for kk, vv in r.items() if kk not in ('max_abs_daily_residual', 'cumulative_residual', 'min_flux', 'min_state', 'max_SA_minus_cap', 'any_nan')))
    for c, g in grads.items():
        print(c, json.dumps(g if c.endswith("_fd") else {k: f"{v:.2e}" for k, v in g.items()}))


if __name__ == "__main__":
    main()
