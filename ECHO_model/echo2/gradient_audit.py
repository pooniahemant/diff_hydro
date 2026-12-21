"""Audit of which trainable quantities influence outputs (EcoHydroGrad v1 vs v2), plus a check of the v1 CAMELS loader.

python -m echo2.gradient_audit -> results/echo2/tests/gradient_audit.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from echo_model.losses import RmseLossComb

from .baseline_v1 import build_v1_net
from .data import Camels32
from .train import build_model, load_config

ROOT = Path(__file__).resolve().parents[1]
V1_THETA = ["INSC", "COEF", "SQ", "SMSC_legacy", "SUB", "CRAK", "K", "col7_unused", "TT", "CFMAX", "CFR", "CWH",
            "col12_unused", "theta_ab", "theta_ak", "theta_cap", "theta_efmax", "theta_wetpoint"]


def gnorm(params):
    g = [p.grad.detach().abs().sum() for p in params if p.grad is not None]
    return float(sum(g)) if g else 0.0


def v1_audit(data, seed=0):
    torch.manual_seed(seed)
    net = build_v1_net()
    net.inittime = 365
    rng = np.random.default_rng(seed)
    b = rng.choice(32, 16, replace=False)
    t0 = rng.choice(data.window_starts(365, 365), 16)
    bt = data.batch(b, t0 - 365, 730)
    # exactly the v1 tensors: x = [P, T, PET, sin, cos], z = [z-scored P, T, PET, frac_snow, 35 attributes]
    x = torch.stack([bt["P"], bt["T"], bt["PET"], bt["sin"], bt["cos"]], -1).permute(1, 0, 2)
    z = torch.cat([bt["Zn"], bt["frac_snow"].view(-1, 1, 1).expand(-1, 730, 1),
                   bt["attrs"].unsqueeze(1).expand(-1, 730, 35)], -1).permute(1, 0, 2)
    y = bt["Q"][:, 365:].t().unsqueeze(-1)
    res = {}
    for which in ["q_loss", "aux_loss"]:
        net.zero_grad()
        out = net(x, z)
        loss = RmseLossComb(0.25)(out, y) if which == "q_loss" else net.get_auxiliary_loss()
        loss.backward()
        r = {"lstmdyn": gnorm(net.lstmdyn.parameters()), "lgAttr": gnorm(net.lgAttr.parameters()),
             "staticFeat": gnorm(net.staticFeat.parameters()),
             "simhyd.dynHead": gnorm(net.simhyd.dynHead.parameters()),
             "simhyd_analysis.dynHead": gnorm(net.simhyd_analysis.dynHead.parameters())}
        W = net.staticOut.weight.grad
        nm = net.nmul
        for f, name in enumerate(V1_THETA):
            r["theta:" + name] = float(W[f * nm:(f + 1) * nm].abs().sum())
        last = net.simhyd.dynHead[-1].weight.grad
        for slot, sl in net.simhyd.dyn_slices.items():
            r["dynHead_out:" + slot] = float(last[sl].abs().sum())
        res[which] = r
    return res


def v2_audit(data, names=("B", "C", "D"), seed=0):
    res = {}
    for nm in names:
        torch.manual_seed(seed)
        cfg = load_config(ROOT / "configs" / "experiments" / f"{nm}.yaml")
        model = build_model(cfg, 35)
        rng = np.random.default_rng(seed)
        b = rng.choice(32, 16, replace=False)
        t0 = rng.choice(data.window_starts(365, 365), 16)
        bt = data.batch(b, t0 - 365, 730)
        params = model.parameters_from_attributes(bt["attrs"], bt["lai_mean"], bt["slope_z"])
        p, rout, wts, u = params
        u.retain_grad()
        rout.retain_grad()
        out = model.simulate(bt, warm=365, params=params)
        loss = RmseLossComb(0.25)(torch.clamp(out["Q"], min=0).t().unsqueeze(-1), bt["Q"][:, 365:].t().unsqueeze(-1))
        loss.backward()
        g = {name: float(u.grad[:, k].abs().sum()) for k, name in enumerate(model.names)}
        g["routing_a"] = float(rout.grad[:, 0].abs().sum())
        g["routing_b"] = float(rout.grad[:, 1].abs().sum())
        g["staticFeat"] = gnorm(model.staticFeat.parameters())
        if hasattr(model, "compWeightBias"):
            g["compWeightBias"] = gnorm([model.compWeightBias])
        g["n_trainable"] = int(sum(p.numel() for p in model.parameters()))
        g["n_zero_grad_tensors"] = int(sum(1 for p in model.parameters() if p.grad is None or float(p.grad.abs().sum()) == 0))
        res[nm] = g
    return res


def v1_loader_check():
    paths = yaml.safe_load((ROOT / "configs" / "data_paths.yaml").read_text())
    from echo_model import data as v1data
    root = Path(paths["camels_root"])
    basin = "01451800"
    forc, area = v1data._read_forcing_file(v1data._find_forcing_file(root, "daymet", basin))
    q = v1data._read_streamflow_file(v1data._find_streamflow_file(root, basin), area)
    attrs = v1data._load_camels_attributes(root).set_index("gauge_id")
    a_km2 = float(attrs.loc[basin, "area_gages2"])
    q_ok = v1data._read_streamflow_file(v1data._find_streamflow_file(root, basin), a_km2)
    neg = 0
    raw_missing = 0
    for b in Camels32().basins:
        f = v1data._find_streamflow_file(root, b)
        dfq = v1data._read_streamflow_file(f, 1.0)
        neg += int((dfq["qobs_mm_day"] < 0).sum())
        raw_missing += int((np.loadtxt(f, usecols=4) == -999).sum())
    return {"basin": basin, "forcing_header_area": area, "area_gages2_km2": a_km2,
            "header_over_gages2": area / a_km2,
            "v1_mean_q_mm_d": float(np.nanmean(q["qobs_mm_day"])), "correct_mean_q_mm_d": float(np.nanmean(q_ok["qobs_mm_day"])),
            "negative_q_days_in_v1_loader_32_basins_full_record": neg, "raw_-999_days_32_basins": raw_missing}


def main():
    data = Camels32()
    stage2 = [n for n in ["B_n1", "B_gw1", "B_ak", "B_int", "B_wp", "B2"] if (ROOT / "configs" / "experiments" / f"{n}.yaml").exists()]
    res = {"v1": v1_audit(data), "v2": v2_audit(data, names=("B", "C", "D", *stage2)), "v1_loader": v1_loader_check()}
    outdir = ROOT / "results" / "echo2" / "tests"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "gradient_audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
