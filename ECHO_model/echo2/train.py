"""Common training protocol for experiments A-D (and ablations).

usage: python -m echo2.train configs/experiments/B.yaml --seed 1 [--smoke]

Protocol (identical for all experiments):
* 32 basins, training WY2006-2014, random 365-day target windows starting on a
  month start, each preceded by a 365-day warm-up inside the training period
  (EcoHydroGrad v1: rho = bufftime = 365, batch 16, Adadelta lr = 1).
* ``init: cache`` (default): the state at the start of the warm-up is taken from
  a cache produced by a gradient-free continuous run from 1995-10-01 (after a
  recycled spin-up) with the current parameters, refreshed every
  ``cache_every`` epochs.  This lets slow stores carry multi-year memory into
  training windows.  ``init: zero`` reproduces EcoHydroGrad v1 (zero storage at the start
  of each warm-up).
* No early stopping and no model selection on the test period: the final
  checkpoint is evaluated.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .baseline_v1 import V1Adapter
from .data import Camels32
from .losses import anomaly_nse_loss, monthly_means, q_loss
from .model import EchoV2, ModelConfig, rows_select
from .physics import StepConfig

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = dict(epochs=100, iters_per_epoch=18, batch=16, rho=365, warm=365, lr=1.0, adadelta_rho=0.9,
                     init="cache", cache_every=5, spin_cycles=2)
DEFAULT_LOSS = dict(q_alpha=0.25, w_et=0.0, w_tws=0.0)


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["train"] = {**DEFAULT_TRAIN, **cfg.get("train", {})}
    cfg["loss"] = {**DEFAULT_LOSS, **cfg.get("loss", {})}
    return cfg


def build_model(cfg, nattr):
    if cfg["model"] == "v1":
        return V1Adapter(nattr=nattr, hidden=cfg.get("hidden", 64), nmul=cfg.get("nmul", 4))
    mc = dict(cfg.get("model_cfg", {}))
    step = StepConfig(**cfg.get("step", {}))
    return EchoV2(ModelConfig(step=step, **mc), nattr)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class StateCache:
    def __init__(self, model, data, warm_starts, spin_cycles, device):
        self.model, self.data, self.device = model, data, device
        self.warm_starts = np.unique(warm_starts)
        self.spin = data.full(device, start=0, stop=data.slice("spinup").stop)
        self.full = data.full(device, start=0, stop=data.slice("train").stop)
        self.cycles = spin_cycles
        self.states = None

    def refresh(self):
        kw = {"need_et": False} if isinstance(self.model, V1Adapter) else {}
        with torch.no_grad():
            s0 = self.model.spinup(self.spin, cycles=self.cycles)
            out = self.model.simulate(self.full, init_state=s0, capture_idx=self.warm_starts, **kw)
        self.states = out["captured"]

    def get(self, basins, warm_starts):
        nmul = self.model.nmul
        parts = [rows_select(self.states[int(t)], [b], nmul) for b, t in zip(basins, warm_starts)]
        return {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}


def run_continuous(model, data, device="cpu", spin_cycles=2):
    """Gradient-free run over the full record (1995-10-01 .. 2014-09-30) from the recycled spin-up state."""
    kw = {"need_et": True} if isinstance(model, V1Adapter) else {}
    with torch.no_grad():
        s0 = model.spinup(data.full(device, start=0, stop=data.slice("spinup").stop), cycles=spin_cycles)
        out = model.simulate(data.full(device), init_state=s0, return_diag=True, **kw)
    res = {}
    for k, v in out.items():
        if torch.is_tensor(v) and v.dim() == 2 and v.shape[0] == data.nb and v.shape[1] == data.nt:
            res[k] = v.cpu().numpy().astype(np.float32)
    res["weights"] = out["weights"].cpu().numpy()
    res["init_storage"] = (out["init_storage"].cpu().numpy() if "init_storage" in out
                           else sum(s0[k] for k in s0).view(data.nb, -1).mul(out["weights"]).sum(1).cpu().numpy())
    if "params_rows" in out:
        for k, v in out["params_rows"].items():
            res["param_" + k] = v.view(data.nb, -1).cpu().numpy()
    if "CAP_rows" in out:
        res["param_CAP"] = out["CAP_rows"].view(data.nb, -1).cpu().numpy()
    res["route_rows"] = out["route_rows"].view(data.nb, -1, 2).cpu().numpy()
    return res


def train(cfg, out_dir, seed, device="cpu", threads=1, smoke=False, cv_fold=None):
    torch.set_num_threads(threads)
    seed_all(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tc, lc = dict(cfg["train"]), cfg["loss"]
    if smoke:
        tc.update(epochs=2, iters_per_epoch=3, cache_every=1)
    data = Camels32(ROOT / cfg["data_cache"]) if cfg.get("data_cache") else Camels32()
    model = build_model(cfg, data.arr["attrs_norm"].shape[1]).to(device)
    (out_dir / "config_resolved.json").write_text(json.dumps({"config": cfg, "seed": seed, "train": tc, "cv_fold": cv_fold,
                                                              "model": model.config_dict()}, indent=1, default=str))
    opt = torch.optim.Adadelta(model.parameters(), lr=tc["lr"], rho=tc["adadelta_rho"])
    rho, warm = tc["rho"], tc["warm"]
    mask = data.cv_train_mask(cv_fold) if cv_fold is not None else None
    starts = data.window_starts(warm, rho, mask)
    rng = np.random.default_rng(seed)
    cache = None
    if tc["init"] == "cache":
        cache = StateCache(model, data, starts - warm, tc["spin_cycles"], device)
        cache.refresh()
    need_et = lc["w_et"] > 0 or lc["w_tws"] > 0
    log_path = out_dir / "train_log.csv"
    fields = ["epoch", "loss", "loss_q", "loss_et", "loss_tws", "aux", "skipped", "seconds"]
    with log_path.open("w", newline="") as f:
        csv.writer(f).writerow(fields)
    t_start = time.time()
    for ep in range(1, tc["epochs"] + 1):
        t_ep = time.time()
        acc = {k: [] for k in ["loss", "loss_q", "loss_et", "loss_tws", "aux"]}
        skipped = 0
        for _ in range(tc["iters_per_epoch"]):
            b = rng.choice(data.nb, size=min(tc["batch"], data.nb), replace=False)
            t0 = rng.choice(starts, size=len(b))
            ws = t0 - warm
            batch = data.batch(b, ws, warm + rho, device)
            init = cache.get(b, ws) if cache is not None else None
            kw = {"need_et": need_et} if isinstance(model, V1Adapter) else {}
            out = model.simulate(batch, init_state=init, warm=warm, **kw)
            lq = q_loss(torch.clamp(out["Q"], min=0.0), batch["Q"][:, warm:], lc["q_alpha"])
            loss = lq + out["aux_loss"]
            le = lt = None
            if lc["w_et"] > 0:
                le = anomaly_nse_loss(monthly_means(out["ET"], data, ws, warm), data.et_fluxcom_mmd, b)
                if le is not None:
                    loss = loss + lc["w_et"] * le
            if lc["w_tws"] > 0:
                lt = anomaly_nse_loss(monthly_means(out["TWS"], data, ws, warm), data.twsa, b, data.mascon_weight)
                if lt is not None:
                    loss = loss + lc["w_tws"] * lt
            if not torch.isfinite(loss):
                skipped += 1
                continue
            opt.zero_grad()
            loss.backward()
            bad = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())
            if bad:
                skipped += 1
                continue
            opt.step()
            acc["loss"].append(loss.item())
            acc["loss_q"].append(lq.item())
            acc["loss_et"].append(le.item() if le is not None else np.nan)
            acc["loss_tws"].append(lt.item() if lt is not None else np.nan)
            acc["aux"].append(float(out["aux_loss"].detach()))
        row = [ep] + [float(np.nanmean(acc[k])) if len(acc[k]) and np.isfinite(acc[k]).any() else np.nan
                      for k in ["loss", "loss_q", "loss_et", "loss_tws", "aux"]] + [skipped, round(time.time() - t_ep, 1)]
        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"[{cfg['name']} s{seed}] ep {ep} loss {row[1]:.4f} q {row[2]:.4f} skipped {skipped}", flush=True)
        if cache is not None and ep % tc["cache_every"] == 0 and ep < tc["epochs"]:
            cache.refresh()
        if ep % 25 == 0 or ep == tc["epochs"]:
            torch.save(model.state_dict(), out_dir / f"model_ep{ep}.pt")
    res = run_continuous(model, data, device, tc["spin_cycles"])
    np.savez_compressed(out_dir / "predictions.npz", **res)
    (out_dir / "done.json").write_text(json.dumps({"seconds": round(time.time() - t_start, 1), "epochs": tc["epochs"]}))
    return model, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cv-fold", type=int, default=None, help="blocked cross-validation fold (0-2), see data.CV_BLOCKS")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tag = "smoke" if a.smoke else ("cv" if a.cv_fold is not None else cfg.get("runs_dir", "runs"))
    run = f"{cfg['name']}_f{a.cv_fold}_s{a.seed}" if a.cv_fold is not None else f"{cfg['name']}_s{a.seed}"
    out = a.out or ROOT / "results" / "echo2" / tag / run
    train(cfg, out, a.seed, a.device, a.threads, a.smoke, a.cv_fold)


if __name__ == "__main__":
    main()
