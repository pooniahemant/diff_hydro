"""One-at-a-time sensitivity of trained EcoHydroGrad v2 models.

Each physical parameter is shifted by +/-0.1 in its normalised [0, 1] range (10 % of
its admissible range) for every basin and component, and the full record is re-run.
Reported: median over basins of the absolute change (test period, WY2002-2005) in
mean Q, NSE, mean ET, Q5 (low flow), lag-1-year autocorrelation of monthly
baseflow, TWS anomaly amplitude, and mean accessible storage.

python -m echo2.sensitivity B_s1 C_s1 D_s1
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import Camels32
from .evaluate import nse
from .model import EchoV2
from .train import build_model, load_config

ROOT = Path(__file__).resolve().parents[1]


def run(model, data, u_rows, rout, wts, full, s_spin, test):
    p = model.params_from_u(u_rows, full["lai_mean"], full["slope_z"])
    params = (p, rout, wts, u_rows)
    spin = {k: v[:, : data.slice("spinup").stop] if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == data.nt else v
            for k, v in full.items()}
    with torch.no_grad():
        state = None
        for c in range(2):
            o = model.simulate(spin, init_state=state, params=params)
            state = o["final_state"]
            if c == 0:
                ks = p["KS"]
                state = dict(state)
                state["GW"] = o["recharge_rows_mean"] * (1 - ks) / ks
        out = model.simulate(full, init_state=state, params=params, return_diag=True)
    Q = out["Q"].numpy()[:, test]
    ET = out["ET"].numpy()[:, test]
    TWS = out["TWS"].numpy()[:, test]
    QS = out["Q_slow"].numpy()[:, test]
    SA = out["S_SA"].numpy()[:, test]
    return dict(Q=Q, ET=ET, TWS=TWS, QS=QS, SA=SA)


def indicators(r, qobs):
    nb = r["Q"].shape[0]
    res = {}
    res["Q_mean"] = r["Q"].mean(1)
    res["NSE"] = np.array([nse(qobs[i], r["Q"][i]) for i in range(nb)])
    res["ET_mean"] = r["ET"].mean(1)
    res["Q5"] = np.percentile(r["Q"], 5, axis=1)
    res["TWS_std"] = r["TWS"].std(1)
    res["SA_mean"] = r["SA"].mean(1)
    qs_m = r["QS"][:, : (r["QS"].shape[1] // 30) * 30].reshape(nb, -1, 30).mean(2)
    res["baseflow_acf12"] = np.array([np.corrcoef(x[:-12], x[12:])[0, 1] if x.std() > 0 else np.nan for x in qs_m])
    return res


def main(names):
    data = Camels32()
    full = data.full()
    test = data.slice("test")
    qobs = data.arr["q_obs"][:, test]
    rows = []
    for name in names:
        d = Path(name) if "/" in name else ROOT / "results" / "echo2" / "runs" / name
        name = d.name
        cfg = load_config(ROOT / "configs" / "experiments" / f"{name.rsplit('_s', 1)[0]}.yaml")
        model = build_model(cfg, 35)
        ck = sorted(d.glob("model_ep*.pt"), key=lambda f: int(f.stem.split("ep")[1]))[-1]
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        assert isinstance(model, EchoV2)
        with torch.no_grad():
            p, rout, wts, u = model.parameters_from_attributes(full["attrs"], full["lai_mean"], full["slope_z"])
        base = indicators(run(model, data, u, rout, wts, full, None, test), qobs)
        for k, pname in enumerate(model.names):
            for delta in (-0.1, 0.1):
                u2 = u.clone()
                u2[:, k] = torch.clamp(u2[:, k] + delta, 0.0, 1.0)
                ind = indicators(run(model, data, u2, rout, wts, full, None, test), qobs)
                r = dict(run=name, param=pname, delta=delta)
                for m in base:
                    r[m] = float(np.nanmedian(np.abs(ind[m] - base[m])))
                    if m in ("Q_mean", "ET_mean", "Q5", "TWS_std", "SA_mean"):
                        r[m + "_rel"] = float(np.nanmedian(np.abs(ind[m] - base[m]) / np.maximum(np.abs(base[m]), 1e-6)))
                rows.append(r)
            print(name, pname, flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "echo2" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "sensitivity_oat.csv", index=False)
    print(df.groupby(["run", "param"]).mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["B_s1", "C_s1", "D_s1"])
