"""Evaluation of trained runs (predictions.npz from ``train.run_continuous``).

python -m echo2.evaluate [--runs results/echo2/runs] -> results/echo2/eval/{metrics_basin.csv, summary.csv, ...}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Camels32

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------- streamflow metrics
def _ok(o, s):
    m = np.isfinite(o) & np.isfinite(s)
    return o[m], s[m]


def nse(o, s):
    o, s = _ok(o, s)
    return 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def kge(o, s):
    o, s = _ok(o, s)
    r = np.corrcoef(o, s)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def log_nse(o, s):
    o, s = _ok(o, s)
    eps = 0.01 * o.mean()
    return nse(np.log(o + eps), np.log(s + eps))


def pbias(o, s):
    o, s = _ok(o, s)
    return 100 * (s.sum() - o.sum()) / o.sum()


def fdc_metrics(o, s):
    """Yilmaz et al. (2008) FHV (top 2 %), FLV (bottom 30 %, log space) and FMS (20-70 % slope), in %."""
    o, s = _ok(o, s)
    os_, ss = np.sort(o)[::-1], np.sort(s)[::-1]
    n = len(os_)
    h = max(1, int(0.02 * n))
    fhv = 100 * (ss[:h].sum() - os_[:h].sum()) / os_[:h].sum()
    lo = int(0.7 * n)
    eps = 1e-6
    ol, sl = np.log(os_[lo:] + eps), np.log(ss[lo:] + eps)
    olm, slm = np.log(os_[-1] + eps), np.log(ss[-1] + eps)
    den = np.sum(ol - olm)
    flv = -100 * (np.sum(sl - slm) - den) / den if abs(den) > 1e-9 else np.nan
    i20, i70 = int(0.2 * n), int(0.7 * n)
    fo = np.log(os_[i20] + eps) - np.log(os_[i70] + eps)
    fs = np.log(ss[i20] + eps) - np.log(ss[i70] + eps)
    fms = 100 * (fs - fo) / fo if abs(fo) > 1e-9 else np.nan
    return fhv, flv, fms


def low_flow_spells(q, thr):
    """Mean and maximum duration (days) of spells with q < thr, and number of spells per year."""
    below = np.isfinite(q) & (q < thr)
    d, runs = 0, []
    for b in below:
        if b:
            d += 1
        elif d:
            runs.append(d)
            d = 0
    if d:
        runs.append(d)
    if not runs:
        return 0.0, 0.0, 0.0
    return float(np.mean(runs)), float(np.max(runs)), len(runs) / (len(q) / 365.25)


def recession(q):
    """Recession analysis on days with dQ/dt < 0 sustained >= 5 days (first 2 days of each event skipped).
    Returns (b, median k): -dQ/dt = a Q^b fitted in log space, k = median Q_{t+1}/Q_t."""
    q = np.asarray(q, float)
    dq = np.diff(q)
    dec = np.isfinite(dq) & (dq < 0)
    sel = np.zeros_like(dec)
    i = 0
    while i < len(dec):
        if dec[i]:
            j = i
            while j < len(dec) and dec[j]:
                j += 1
            if j - i >= 5:
                sel[i + 2:j] = True
            i = j
        else:
            i += 1
    qq, rr = q[:-1][sel], -dq[sel]
    m = (qq > 0) & (rr > 0)
    if m.sum() < 20:
        return np.nan, np.nan
    b = np.polyfit(np.log(qq[m]), np.log(rr[m]), 1)[0]
    k = np.median(q[1:][sel][m] / qq[m])
    return float(b), float(k)


def recession_days(q):
    """Days used by ``recession``: inside decreasing spells of >= 5 days, first 2 days skipped."""
    q = np.asarray(q, float)
    dq = np.diff(q)
    dec = np.isfinite(dq) & (dq < 0)
    sel = np.zeros_like(dec)
    i = 0
    while i < len(dec):
        if dec[i]:
            j = i
            while j < len(dec) and dec[j]:
                j += 1
            if j - i >= 5:
                sel[i + 2:j] = True
            i = j
        else:
            i += 1
    return sel


def recession_b_on(q, sel):
    """Recession exponent b of q evaluated on a given day selection (e.g. the observed recession days).
    Observed USGS low flows are reported with 2-3 significant digits, so flat days break observed
    spells while a smooth simulation keeps receding; evaluating both on the observed days removes that
    sampling difference."""
    q = np.asarray(q, float)
    dq = np.diff(q)
    qq, rr = q[:-1][sel], -dq[sel]
    m = np.isfinite(qq) & np.isfinite(rr) & (qq > 0) & (rr > 0)
    if m.sum() < 20:
        return np.nan
    return float(np.polyfit(np.log(qq[m]), np.log(rr[m]), 1)[0])


def low_flow_recession(q, thr, min_run=3):
    """Median daily recession ratio Q_{t+1}/Q_t on days with q < thr inside >= min_run-day decreasing runs
    (1 = no recession; e-folding time -1/ln(k) days)."""
    q = np.asarray(q, float)
    dq = np.diff(q)
    dec = np.isfinite(dq) & (dq < 0)
    run = np.zeros(len(dec), int)
    for t in range(len(dec)):
        run[t] = run[t - 1] + 1 if (t and dec[t]) else int(dec[t])
    m = (run >= min_run) & (q[:-1] < thr) & (q[:-1] > 0)
    return float(np.median(q[1:][m] / q[:-1][m])) if m.sum() > 20 else np.nan


def bfi(q, alpha=0.925, passes=3):
    """Lyne-Hollick baseflow index."""
    q = np.asarray(q, float)
    if not np.isfinite(q).all():
        q = pd.Series(q).interpolate(limit_direction="both").to_numpy()
    b = q.copy()
    for p in range(passes):
        x = b if p == 0 else b
        y = x[::-1] if p % 2 else x
        f = np.zeros_like(y)
        for t in range(1, len(y)):
            f[t] = alpha * f[t - 1] + 0.5 * (1 + alpha) * (y[t] - y[t - 1])
            f[t] = min(max(f[t], 0.0), y[t])
        bf = y - f
        b = bf[::-1] if p % 2 else bf
    return float(b.sum() / q.sum())


# ---------------------------------------------------------------------- helpers
def monthly(x_daily, data, sl):
    df = pd.DataFrame(x_daily[:, sl].T, index=data.dates[sl])
    return df.resample("ME").mean().T.to_numpy(), df.resample("ME").mean().index.to_period("M")


def month_idx(data, periods):
    return np.array([data.months.get_loc(p) for p in periods])


def realized_asrz(sa):
    """B26 Eq. 2 on the analysis window: aSrz_t = Sa_t - min_tau Sa_tau; capacity = max_t aSrz_t."""
    a = sa - np.nanmin(sa)
    return a, float(np.nanmax(a))


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 5 else np.nan


def anomaly_nse(o, s):
    m = np.isfinite(o) & np.isfinite(s)
    if m.sum() < 6:
        return np.nan
    o, s = o[m] - o[m].mean(), s[m] - s[m].mean()
    return float(1 - np.sum((s - o) ** 2) / np.sum(o ** 2))


# ---------------------------------------------------------------------- per-run evaluation
def evaluate_run(pred, data, name, seed):
    rows = []
    P = data.arr["prcp"]
    Qo = data.arr["q_obs"]
    analysis = slice(data.slice("test").start, data.slice("train").stop)
    for period in ["test", "train"]:
        sl = data.slice(period)
        et_m, per = monthly(pred["ET"], data, sl)
        mi = month_idx(data, per)
        tws_full, per_full = monthly(pred["TWS"], data, slice(0, data.nt))
        ref = [(p.year >= 2004) & (p.year <= 2009) for p in per_full]
        tws_anom = tws_full - tws_full[:, ref].mean(1, keepdims=True)                 # same reference as GRACE
        mi_full = month_idx(data, per_full)
        in_period = np.isin(mi_full, mi)
        for i, b in enumerate(data.basins):
            o, s = Qo[i, sl], pred["Q"][i, sl]
            fhv, flv, fms = fdc_metrics(o, s)
            thr = np.nanpercentile(Qo[i, sl], 20)
            spo, spo_max, nfo = low_flow_spells(o, thr)
            sps, sps_max, nfs = low_flow_spells(s, thr)
            bo, ko = recession(o)
            bs, ks = recession(s)
            bs_od = recession_b_on(s, recession_days(o))
            thr_low = np.nanpercentile(o, 30)
            klo, kls = low_flow_recession(o, thr_low), low_flow_recession(s, np.nanpercentile(s, 30))
            lowdays = np.isfinite(o) & (o <= np.nanpercentile(o, 30))
            lfb = 100 * (s[lowdays].sum() - o[lowdays].sum()) / max(o[lowdays].sum(), 1e-6)
            qm_o = pd.Series(o, index=data.dates[sl]).resample("ME").mean().to_numpy()
            qm_s = pd.Series(s, index=data.dates[sl]).resample("ME").mean().to_numpy()
            r = dict(run=name, exp=name.rsplit("_s", 1)[0], seed=seed, period=period, basin=b,
                     NSE=nse(o, s), KGE=kge(o, s), logNSE=log_nse(o, s), PBIAS=pbias(o, s), FHV=fhv, FLV=flv, FMS=fms,
                     LowFlowBias=float(lfb), NSE_monthly=nse(qm_o, qm_s),
                     spell_mean_obs=spo, spell_mean_sim=sps, spell_max_obs=spo_max, spell_max_sim=sps_max,
                     spell_n_obs=nfo, spell_n_sim=nfs, rec_b_obs=bo, rec_b_sim=bs, rec_k_obs=ko, rec_k_sim=ks,
                     rec_b_sim_obsdays=bs_od, k_low_obs=klo, k_low_sim=kls,
                     dry_frac_obs=float(np.nanmean(o < 0.01)), dry_frac_sim=float(np.nanmean(s < 0.01)),
                     Q05_ratio=float(np.nanpercentile(s, 5) / max(np.nanpercentile(o, 5), 1e-3)),
                     BFI_obs=bfi(o), BFI_sim=bfi(s))
            # ET vs FLUXCOM / GLEAM (monthly, mm/d)
            for src, tab in [("fluxcom", data.et_fluxcom_mmd), ("gleam", data.et_gleam_mmd)]:
                ob = tab[i, mi]
                r[f"ET_r_{src}"] = corr(ob, et_m[i])
                r[f"ET_anomNSE_{src}"] = anomaly_nse(ob, et_m[i])
                m = np.isfinite(ob)
                r[f"ET_bias_{src}_mm_yr"] = float((et_m[i][m] - ob[m]).mean() * 365.25) if m.any() else np.nan
            if "E_int" in pred:
                ei_m, _ = monthly(pred["E_int"], data, sl)
                ob = data.ei_gleam_mmd[i, mi]
                m = np.isfinite(ob)
                r["Ei_bias_gleam_mm_yr"] = float((ei_m[i][m] - ob[m]).mean() * 365.25) if m.any() else np.nan
                r["Ei_r_gleam"] = corr(ob, ei_m[i])
            # long-term balances
            r["P_mm_yr"] = float(np.nanmean(P[i, sl]) * 365.25)
            r["Qobs_mm_yr"] = float(np.nanmean(o) * 365.25)
            r["Qsim_mm_yr"] = float(np.nanmean(s) * 365.25)
            r["ETsim_mm_yr"] = float(np.nanmean(pred["ET"][i, sl]) * 365.25)
            r["PET_mm_yr"] = float(np.nanmean(data.arr["pet_harg"][i, sl]) * 365.25)
            r["Rn_lambda_mm_yr"] = float(np.nanmean(np.clip(data.arr["rn"][i, sl], 0, None)) * 0.0864 / 2.45 * 365.25)
            r["ETfluxcom_mm_yr"] = float(np.nanmean(data.et_fluxcom_mmd[i, mi]) * 365.25)
            # GRACE (basin-sampled mascon values; NOT an independent basin-scale observation)
            g = data.twsa[i, mi_full[in_period]]
            r["TWSA_r_grace"] = corr(g, tws_anom[i, in_period])
            r["TWSA_amp_sim_mm"] = float(np.nanstd(tws_anom[i, in_period]))
            r["TWSA_amp_grace_mm"] = float(np.nanstd(g))
            rows.append(r)
    # storage / capacity / closure over the analysis window (WY2002-2014)
    store = []
    for i, b in enumerate(data.basins):
        sa = pred["S_SA"][i, analysis]
        a, capr = realized_asrz(sa)
        w = pred["weights"][i]
        d = dict(run=name, exp=name.rsplit("_s", 1)[0], seed=seed, basin=b, aSrz_capacity_realized=capr,
                 aSrz_mean=float(np.mean(a)), Sa_mean=float(np.mean(sa)))
        if "param_CAP" in pred:
            d["theta_cap"] = float((pred["param_CAP"][i] * w).sum())
            d["theta_cap_min"], d["theta_cap_max"] = float(pred["param_CAP"][i].min()), float(pred["param_CAP"][i].max())
        for k in ["AK", "WP", "EFMAX", "KS", "KF", "PERC", "VEG", "C_INT", "INSC", "CAPB", "CFMAX", "TT"]:
            if "param_" + k in pred:
                d[k] = float((pred["param_" + k][i] * w).sum())
        if "param_KS" in pred:
            d["slow_store_timescale_d"] = float((w / pred["param_KS"][i]).sum())
            d["KS_spread_log10"] = float(np.log10(pred["param_KS"][i].max() / pred["param_KS"][i].min()))
            d["slow_store_timescale_median_d"] = float(np.median(1.0 / pred["param_KS"][i]))
        if "param_AK" in pred:
            d["AK_min"] = float(pred["param_AK"][i].min())
        # closure: P - ET - Q_unrouted - dS over the full record, and with routing transit storage
        S = sum(pred[k][i] for k in pred if k.startswith("S_"))
        dS = S[-1] - pred["init_storage"][i]
        Pc = data.arr["prcp"][i].sum()
        res_unrouted = Pc - pred["ET"][i].sum() - pred["Q_unrouted"][i].sum() - dS
        transit = pred["Q_unrouted"][i].sum() - pred["Q"][i].sum()
        d["closure_unrouted_mm"] = float(res_unrouted)
        d["closure_routed_mm"] = float(Pc - pred["ET"][i].sum() - pred["Q"][i].sum() - dS - transit)
        d["routing_transit_end_mm"] = float(transit)
        d["closure_rel_P"] = float(abs(res_unrouted) / Pc)
        if "process_residual" in pred:
            d["v1_process_residual_abs_sum_mm"] = float(np.abs(pred["process_residual"][i]).sum())
            d["v1_process_residual_sum_mm"] = float(pred["process_residual"][i].sum())
        # inter-annual memory: Q_y = a P_y + b P_{y-1} + c over WY2002-2014 (obs vs sim); b/a = carry-over ratio
        wy = data.dates.year + (data.dates.month >= 10)
        yrs = np.arange(2002, 2015)
        Py = np.array([np.nanmean(data.arr["prcp"][i][wy == y]) for y in yrs]) * 365.25
        Ppy = np.array([np.nanmean(data.arr["prcp"][i][wy == y - 1]) for y in yrs]) * 365.25
        X = np.c_[Py, Ppy, np.ones_like(Py)]
        for lab, q in [("obs", data.arr["q_obs"][i]), ("sim", pred["Q"][i])]:
            Qy = np.array([np.nanmean(q[wy == y]) for y in yrs]) * 365.25
            coef = np.linalg.lstsq(X, Qy, rcond=None)[0]
            d[f"carry_a_{lab}"], d[f"carry_b_{lab}"] = float(coef[0]), float(coef[1])
        mins = {k: float(pred[k][i].min()) for k in pred if k.startswith("S_")}
        d["min_state_mm"] = min(mins.values())
        d["min_Q_unrouted"] = float(pred["Q_unrouted"][i].min())
        d["GW_trend_mm_yr"] = float(np.polyfit(np.arange(data.nt) / 365.25, pred["S_GW"][i], 1)[0])
        store.append(d)
    return rows, store


def summarise(df, metrics=("NSE", "KGE", "logNSE", "NSE_monthly", "PBIAS", "FHV", "FLV", "LowFlowBias")):
    out = []
    for (exp, period), g in df.groupby(["exp", "period"]):
        per_seed = g.groupby("seed")[list(metrics)].median()
        r = dict(exp=exp, period=period, n_seeds=len(per_seed))
        for m in metrics:
            r[m + "_median"] = float(per_seed[m].mean())
            r[m + "_seed_min"] = float(per_seed[m].min())
            r[m + "_seed_max"] = float(per_seed[m].max())
        out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "echo2" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "echo2" / "eval"))
    ap.add_argument("--cache", default=None, help="data cache directory (default: the 32-basin cache)")
    a = ap.parse_args()
    data = Camels32(a.cache) if a.cache else Camels32()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, store = [], []
    for d in sorted(Path(a.runs).glob("*_s*")):
        f = d / "predictions.npz"
        if not f.exists():
            continue
        pred = dict(np.load(f))
        pred["init_storage"] = np.asarray(pred["init_storage"]).reshape(-1)
        name = d.name
        seed = int(name.rsplit("_s", 1)[1])
        r, s = evaluate_run(pred, data, name, seed)
        rows += r
        store += s
        print("evaluated", name, flush=True)
    df = pd.DataFrame(rows)
    st = pd.DataFrame(store)
    df.to_csv(out / "metrics_basin.csv", index=False)
    st.to_csv(out / "storage_params_closure.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.to_string())


if __name__ == "__main__":
    main()
