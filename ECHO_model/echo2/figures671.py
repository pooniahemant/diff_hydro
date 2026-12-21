"""Figures for B2 trained on all 671 CAMELS basins (EXPERIMENTS.md section 5).

python -m echo2.figures671 [--exp B2_671] ->
  results/echo2/figures671/fig671_01_skill.{png,pdf}     NSE and KGE maps (test) and CDFs (test, train)
  results/echo2/figures671/fig671_02_et_scatter.{png,pdf} ET: model vs FLUXCOM, GLEAM, P - Q and monthly FLUXCOM
  results/echo2/eval671/summary_fig671_B2_671.csv           numbers quoted in the figures

With --cache/--eval/--runs/--fig-dir/--prefix/--exp the same figures are made for the 32-basin runs.

Per-basin values are medians over seeds. White background, black text, one blue ramp for the maps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap

from .data import Camels32
from .evaluate import month_idx, monthly
from .figures import ACCENT, INK, LIGHT, MID, light_grid  # also applies the shared rcParams
from .select_basins import load_camels_attributes

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache" / "camels671"
EVAL = ROOT / "results" / "echo2" / "eval671"
RUNS = ROOT / "results" / "echo2" / "runs671"
FIG = ROOT / "results" / "echo2" / "figures671"
PREFIX = "fig671"
RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#eef3fa", "#9cc2ee", ACCENT, "#0b3c7d"])


def save(fig, name):
    global FIG
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def gauge_locations(basins):
    paths = yaml.safe_load((ROOT / "configs" / "data_paths.yaml").read_text())
    a = load_camels_attributes(paths["camels_attr_dir"]).set_index("basin_id")
    return a.loc[basins, "gauge_lon"].to_numpy(float), a.loc[basins, "gauge_lat"].to_numpy(float)


OUTLINES = ROOT / "data_cache" / "camels671_basin_outlines.gpkg"   # simplified polygons of all 671 basins (context)


def skill_map(ax, lon, lat, v, title, label):
    if OUTLINES.exists():
        import geopandas as gpd
        gpd.read_file(OUTLINES).plot(ax=ax, facecolor="#e3e3e3", edgecolor="none", zorder=0)
    order = np.argsort(v)                                   # best basins drawn last (on top)
    sc = ax.scatter(lon[order], lat[order], c=np.clip(v[order], 0, 1), cmap=RAMP, vmin=0, vmax=1,
                    s=9 if len(v) > 100 else 16, edgecolor=INK, linewidths=0.25, zorder=2)
    neg = v < 0
    ax.scatter(lon[neg], lat[neg], s=10, marker="x", color=INK, linewidths=0.7, zorder=3,
               label=f"< 0 ({neg.sum()} basin{'' if neg.sum() == 1 else 's'})")
    ax.set_aspect(1.0 / np.cos(np.deg2rad(38.0)))
    ax.set_xlim(-125.5, -66.5)
    ax.set_ylim(24.0, 50)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title)
    ax.legend(loc="lower left", bbox_to_anchor=(0.42, -0.03), handletextpad=0.2, borderaxespad=0.1)   # Gulf of Mexico
    cax = ax.inset_axes([0.03, 0.07, 0.30, 0.035])                                                      # Pacific / Mexico
    cb = plt.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.5)
    cax.set_title(label + " (clipped at 0)", fontsize=6.5, fontweight="normal", loc="center", pad=2)


def cdf(ax, vals, label, color, ls):
    v = np.sort(np.clip(vals[np.isfinite(vals)], -1, 1))
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, ls=ls, label=label)


def fig_skill(df, data, exp):
    lon, lat = gauge_locations(data.basins)
    m = df[df.exp == exp].groupby(["period", "basin"])[["NSE", "KGE"]].median().reset_index()
    te = m[m.period == "test"].set_index("basin").loc[data.basins]
    tr = m[m.period == "train"].set_index("basin").loc[data.basins]
    fig = plt.figure(figsize=(7.2, 4.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.28, wspace=0.12)
    for k, met in enumerate(["NSE", "KGE"]):
        ax = fig.add_subplot(gs[0, k])
        v = te[met].to_numpy()
        skill_map(ax, lon, lat, v, f"{'ab'[k]}  {met}, test WY2002-2005 (median {np.nanmedian(v):.2f})", met)
        ax2 = fig.add_subplot(gs[1, k])
        cdf(ax2, tr[met].to_numpy(), f"train WY2006-2014 (median {np.nanmedian(tr[met]):.2f})", LIGHT, "--")
        cdf(ax2, v, f"test WY2002-2005 (median {np.nanmedian(v):.2f})", ACCENT, "-")
        ax2.axvline(0, color=LIGHT, lw=0.6, ls=":", zorder=0)
        ax2.set_xlim(-1, 1)
        ax2.set_xlabel(f"{met} (values < -1 drawn at -1)")
        ax2.set_ylabel(f"Fraction of {data.nb} basins" if k == 0 else "")
        ax2.set_title(f"{'cd'[k]}  {met} distribution")
        ax2.legend(loc="upper left", frameon=True, framealpha=1.0, edgecolor="white")
        light_grid(ax2, "both")
    save(fig, f"{PREFIX}_01_skill")
    return te, tr


def stats(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    return dict(n=int(ok.sum()), r=float(np.corrcoef(x, y)[0, 1]), bias=float(np.mean(y - x)),
                rmse=float(np.sqrt(np.mean((y - x) ** 2))))


def et_panel(ax, x, y, xlabel, title, lim):
    s = stats(x, y)
    ax.scatter(x, y, s=7, facecolor="none", edgecolor=MID, linewidths=0.5)
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.text(0.03, 0.97, f"n = {s['n']}\nr = {s['r']:.2f}\nbias = {s['bias']:+.0f} mm/yr\nRMSE = {s['rmse']:.0f} mm/yr",
            transform=ax.transAxes, va="top", fontsize=6.8)
    light_grid(ax, "both")
    return s


def fig_et(data, exp, seeds):
    sl = slice(data.slice("test").start, data.slice("train").stop)       # WY2002-2014
    et_m, per = [], None
    for s in seeds:
        pred = np.load(RUNS / f"{exp}_s{s}" / "predictions.npz")
        em, per = monthly(pred["ET"], data, sl)
        et_m.append(em)
    et_m = np.median(np.stack(et_m), 0)                                  # [basins, months], mm/d
    mi = month_idx(data, per)
    days = data.month_ndays[mi][None, :]
    fx, gl = data.et_fluxcom_mmd[:, mi], data.et_gleam_mmd[:, mi]
    both = np.isfinite(fx) & np.isfinite(gl)                             # same months for every product

    def annual(a):
        a = np.where(both, a, np.nan)
        return np.nansum(a * days, 1) / np.nansum(np.where(both, days, 0), 1) * 365.25

    sim, fxa, gla = annual(et_m), annual(fx), annual(gl)
    P = np.nanmean(data.arr["prcp"][:, sl], 1) * 365.25
    qo = data.arr["q_obs"][:, sl]
    qcov = np.isfinite(qo).mean(1)
    pq = np.where(qcov > 0.9, P - np.nanmean(qo, 1) * 365.25, np.nan)
    sim_full = np.nansum(et_m * data.month_ndays[mi][None, :], 1) / data.month_ndays[mi].sum() * 365.25
    top = np.nanmax(np.concatenate([sim, fxa, gla, pq, sim_full]))
    lim = (0, 100 * np.ceil(top * 1.03 / 100))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.0))
    res = {}
    res["fluxcom"] = et_panel(axs[0, 0], fxa, sim, "FLUXCOM X-BASE ET (mm/yr)", "a  Mean annual ET vs FLUXCOM", lim)
    res["fluxcom"]["model_mean_mm_yr"] = float(np.nanmean(sim))
    res["gleam"] = et_panel(axs[0, 1], gla, sim, "GLEAM v4.3a ET (mm/yr)", "b  Mean annual ET vs GLEAM", lim)
    res["p_minus_q"] = et_panel(axs[1, 0], pq, sim_full, "P - Q observed (mm/yr)", "c  Mean annual ET vs water balance", lim)
    axs[0, 0].set_ylabel("Model ET, B2 (mm/yr)")
    axs[1, 0].set_ylabel("Model ET, B2 (mm/yr)")
    ax = axs[1, 1]
    x, y = fx.ravel(), et_m.ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    hb = ax.hexbin(x[ok], y[ok], gridsize=60, extent=(0, 6.5, 0, 6.5), bins="log", cmap="Greys", mincnt=1, linewidths=0)
    ax.plot([0, 6.5], [0, 6.5], color=ACCENT, lw=0.9)
    s = stats(x, y)
    res["fluxcom_monthly"] = s
    ax.text(0.03, 0.97, f"n = {s['n']} basin-months\nr = {s['r']:.2f}\nbias = {s['bias']:+.2f} mm/d", transform=ax.transAxes,
            va="top", fontsize=6.8)
    ax.set_xlim(0, 6.5)
    ax.set_ylim(0, 6.5)
    ax.set_aspect("equal")
    ax.set_xlabel("FLUXCOM X-BASE ET (mm/d)")
    ax.set_ylabel("Model ET, B2 (mm/d)")
    ax.set_title("d  Monthly ET vs FLUXCOM")
    cb = plt.colorbar(hb, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("basin-months per cell")
    fig.text(0.01, 0.005, "WY2002-2014, months with both FLUXCOM and GLEAM in a-b (c: full period, basins with > 90 % Q coverage). "
             "Model ET = transpiration/soil ET + interception; median of 3 seeds.\nFLUXCOM (0.5 deg) and GLEAM (0.1 deg) are "
             "model products, not basin observations; FLUXCOM is known to lie below P - Q (DATA.md).", fontsize=6.3, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, f"{PREFIX}_02_et_scatter")
    return res


def main():
    global CACHE, EVAL, RUNS, FIG, PREFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="B2_671")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--eval", default=str(EVAL))
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--fig-dir", default=str(FIG))
    ap.add_argument("--prefix", default=PREFIX)
    a = ap.parse_args()
    CACHE, EVAL, RUNS, FIG, PREFIX = Path(a.cache), Path(a.eval), Path(a.runs), Path(a.fig_dir), a.prefix
    data = Camels32(CACHE)
    df = pd.read_csv(EVAL / "metrics_basin.csv", dtype={"basin": str})
    seeds = sorted(df[df.exp == a.exp].seed.unique())
    te, tr = fig_skill(df, data, a.exp)
    res = fig_et(data, a.exp, seeds)
    rows = []
    for period, t in [("test", te), ("train", tr)]:
        for met in ["NSE", "KGE"]:
            v = t[met].to_numpy()
            rows.append(dict(item=f"{met}_{period}", median=float(np.nanmedian(v)), q25=float(np.nanpercentile(v, 25)),
                             q75=float(np.nanpercentile(v, 75)), frac_gt_0_5=float(np.mean(v > 0.5)),
                             frac_lt_0=float(np.mean(v < 0))))
    per_seed = df[df.exp == a.exp].groupby(["period", "seed"])[["NSE", "KGE", "logNSE"]].median()
    for (period, seed), r in per_seed.iterrows():
        rows.append(dict(item=f"seed{seed}_{period}", median=float(r["NSE"]), kge_median=float(r["KGE"]),
                         lognse_median=float(r["logNSE"])))
    for k, s in res.items():
        rows.append(dict(item=f"ET_{k}", **s))
    out = pd.DataFrame(rows)
    out.to_csv(EVAL / f"summary_{PREFIX}_{a.exp}.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
