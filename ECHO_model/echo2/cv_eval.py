"""Blocked cross-validation evaluation (stage 2, EXPERIMENTS.md section 4).

For each experiment and seed, the three fold runs ``results/echo2/cv/<exp>_f<k>_s<seed>`` are combined:
fold k contributes its simulation on block k only (data.CV_BLOCKS), which it never saw in training.
The three blocks are contiguous, so the pooled series is an 18-year out-of-sample record
(WY1997-2014) per basin and seed.

python -m echo2.cv_eval -> results/echo2/eval/{cv_metrics_basin.csv, cv_summary.csv, cv_paired_tests.csv}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .data import CV_BLOCKS, Camels32
from .evaluate import (bfi, fdc_metrics, kge, log_nse, low_flow_recession, nse, pbias, recession,
                       recession_b_on, recession_days)

ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / "results" / "echo2" / "cv"
EVAL = ROOT / "results" / "echo2" / "eval"
METRICS = ["NSE", "KGE", "logNSE", "PBIAS", "FHV", "FLV", "LowFlowBias", "rec_b_sim_obsdays", "rec_b_obs", "k_low_sim",
           "k_low_obs", "BFI_sim", "BFI_obs", "NSE_fold_min"]


def pooled(exp, seed, data):
    q = np.full((data.nb, data.nt), np.nan, np.float32)
    for k in range(len(CV_BLOCKS)):
        f = CV / f"{exp}_f{k}_s{seed}" / "predictions.npz"
        if not f.exists():
            return None
        sl = data.cv_block(k)
        q[:, sl] = np.load(f)["Q"][:, sl]
    return q


def main():
    data = Camels32()
    span = slice(data.cv_block(0).start, data.cv_block(len(CV_BLOCKS) - 1).stop)
    runs = sorted({p.name.rsplit("_f", 1)[0] + "|" + p.name.rsplit("_s", 1)[1] for p in CV.glob("*_f*_s*") if p.is_dir()})
    rows = []
    for key in runs:
        exp, seed = key.split("|")
        q = pooled(exp, int(seed), data)
        if q is None:
            print("incomplete", exp, seed)
            continue
        for i, b in enumerate(data.basins):
            o = data.arr["q_obs"][i, span].astype(float)
            s = q[i, span].astype(float)
            fhv, flv, _ = fdc_metrics(o, s)
            low = np.isfinite(o) & (o <= np.nanpercentile(o, 30))
            fold_nse = [nse(data.arr["q_obs"][i, data.cv_block(k)], q[i, data.cv_block(k)]) for k in range(len(CV_BLOCKS))]
            rows.append(dict(exp=exp, seed=int(seed), basin=b, NSE=nse(o, s), KGE=kge(o, s), logNSE=log_nse(o, s),
                             PBIAS=pbias(o, s), FHV=fhv, FLV=flv,
                             LowFlowBias=float(100 * (s[low].sum() - o[low].sum()) / max(o[low].sum(), 1e-6)),
                             rec_b_obs=recession(o)[0], rec_b_sim_obsdays=recession_b_on(s, recession_days(o)),
                             k_low_obs=low_flow_recession(o, np.nanpercentile(o, 30)),
                             k_low_sim=low_flow_recession(s, np.nanpercentile(s, 30)),
                             BFI_obs=bfi(o), BFI_sim=bfi(s), NSE_fold_min=float(np.nanmin(fold_nse)),
                             **{f"NSE_fold{k}": v for k, v in enumerate(fold_nse)}))
        print("pooled", exp, seed, flush=True)
    df = pd.DataFrame(rows)
    EVAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVAL / "cv_metrics_basin.csv", index=False)
    summ = []
    for exp, g in df.groupby("exp"):
        per_seed = g.groupby("seed")[METRICS].median()
        r = dict(exp=exp, n_seeds=len(per_seed))
        for m in METRICS:
            r[m + "_median"] = float(per_seed[m].mean())
            r[m + "_seed_min"], r[m + "_seed_max"] = float(per_seed[m].min()), float(per_seed[m].max())
        r["abs_klow_err_median"] = float((g.groupby("basin")["k_low_sim"].median()
                                          - g.groupby("basin")["k_low_obs"].median()).abs().median())
        summ.append(r)
    pd.DataFrame(summ).to_csv(EVAL / "cv_summary.csv", index=False)
    t = df.groupby(["exp", "basin"]).median(numeric_only=True)
    t["abs_klow_err"] = (t["k_low_sim"] - t["k_low_obs"]).abs()
    t["abs_b_err"] = (t["rec_b_sim_obsdays"] - t["rec_b_obs"]).abs()
    t["abs_LowFlowBias"] = t["LowFlowBias"].abs()
    t["abs_BFI_err"] = (t["BFI_sim"] - t["BFI_obs"]).abs()
    exps = list(t.index.get_level_values(0).unique())
    pt = []
    for a in exps:
        for b in exps:
            if a == b or b != "B":
                continue
            for m in ["NSE", "KGE", "logNSE", "NSE_fold_min", "abs_LowFlowBias", "abs_klow_err", "abs_b_err", "abs_BFI_err"]:
                d = (t.loc[a][m] - t.loc[b][m]).dropna()
                p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
                pt.append(dict(pair=f"{a}-{b}", metric=m, median_diff=float(np.median(d)), n_up=int((d > 0).sum()),
                               n=len(d), wilcoxon_p=float(p)))
    pd.DataFrame(pt).to_csv(EVAL / "cv_paired_tests.csv", index=False)
    print(pd.DataFrame(summ).set_index("exp")[[m + "_median" for m in METRICS]].T.round(3).to_string())
    print(pd.DataFrame(pt).round(4).to_string())


if __name__ == "__main__":
    main()
