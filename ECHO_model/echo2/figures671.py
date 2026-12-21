"""Figure set for B2 trained on all 671 CAMELS basins (RESULTS.md section 12).

python -m echo2.figures671 [--exp B2_671] -> results/echo2/figures671/
  fig671_01_nse_map          NSE map (test) + train/test CDF
  fig671_02_kge_map          KGE map (test) + train/test CDF
  fig671_03_et_corr_map      monthly ET correlation with FLUXCOM and GLEAM, mapped
  fig671_04_et_scatter       mean annual ET vs FLUXCOM, GLEAM, P - Q; monthly ET hexbin
  fig671_05_hydrographs      typical basins (closest to the class-median NSE) in six climate classes
  fig671_06_skill_climate    NSE/KGE by aridity and snow class; NSE vs aridity
  fig671_07_capacity         realized root-zone capacity: map, vs mean LAI, vs aridity
  fig671_08_budyko           observed and simulated evaporative index in Budyko space
  fig671_09_baseflow         BFI, low-flow recession ratio, recession exponent: model vs observed
  fig671_10_grace            correlation with GRACE TWSA (mapped) and its distribution
  results/echo2/eval671/summary_fig671_B2_671.csv   numbers quoted in the figures

With --cache/--eval/--runs/--fig-dir/--prefix/--exp the same figures are made for other runs.
Per-basin values are medians over seeds. White background, black text, grey + one blue ramp/accent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates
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
OUTLINES = ROOT / "data_cache" / "camels671_basin_outlines.gpkg"   # simplified polygons of all 671 basins (context)
RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#eef3fa", "#9cc2ee", ACCENT, "#0b3c7d"])
TEST, TRAIN = "test WY2002-2005", "train WY2006-2014"
_OUTL = None


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def attributes(basins):
    paths = yaml.safe_load((ROOT / "configs" / "data_paths.yaml").read_text())
    return load_camels_attributes(paths["camels_attr_dir"]).set_index("basin_id").loc[basins]


def outlines():
    global _OUTL
    if _OUTL is None and OUTLINES.exists():
        import geopandas as gpd
        _OUTL = gpd.read_file(OUTLINES)
    return _OUTL


# ---------------------------------------------------------------------------- building blocks
def log_ticks(ax, ticks=(0.3, 0.5, 1, 2, 4)):
    from matplotlib.ticker import FixedLocator, NullFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(list(ticks)))
    ax.set_xticklabels([f"{x:g}" for x in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def short_name(name, n=34):
    name = name.title() if name.isupper() else name
    return name if len(name) <= n else name[:n].rsplit(" ", 1)[0] + " ..."


def basin_map(ax, lon, lat, v, vmin, vmax, cbar_label, ticks, below=None, below_label=None, cmap=RAMP):
    """Gauge points coloured by v (clipped to [vmin, vmax]); values < below drawn as x."""
    o = outlines()
    if o is not None:
        o.plot(ax=ax, facecolor="#e3e3e3", edgecolor="none", zorder=0)
    ok = np.isfinite(v)
    order = np.argsort(np.where(ok, v, -np.inf))
    order = order[ok[order]]
    sc = ax.scatter(lon[order], lat[order], c=np.clip(v[order], vmin, vmax), cmap=cmap, vmin=vmin, vmax=vmax,
                    s=11, edgecolor=INK, linewidths=0.25, zorder=2)
    if below is not None:
        neg = ok & (v < below)
        ax.scatter(lon[neg], lat[neg], s=12, marker="x", color=INK, linewidths=0.8, zorder=3,
                   label=f"{below_label} ({neg.sum()} basin{'' if neg.sum() == 1 else 's'})")
        ax.legend(loc="lower left", bbox_to_anchor=(0.42, -0.03), handletextpad=0.2, borderaxespad=0.1)  # Gulf of Mexico
    ax.set_aspect(1.0 / np.cos(np.deg2rad(38.0)))
    ax.set_xlim(-125.5, -66.5)
    ax.set_ylim(24.0, 50)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = ax.inset_axes([0.03, 0.07, 0.30, 0.035])                                            # Pacific / Mexico
    cb = plt.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.5)
    cax.set_title(cbar_label, fontsize=6.5, fontweight="normal", loc="center", pad=2)
    return sc


def cdf(ax, vals, label, color, ls, lo=-1, hi=1):
    v = np.sort(np.clip(vals[np.isfinite(vals)], lo, hi))
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, ls=ls, label=label)


def stats(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    return dict(n=int(ok.sum()), r=float(np.corrcoef(x, y)[0, 1]), bias=float(np.mean(y - x)),
                rmse=float(np.sqrt(np.mean((y - x) ** 2))))


def one_to_one(ax, x, y, xlabel, ylabel, title, lim, unit="", fmt="{:+.0f}", rmse=True):
    s = stats(x, y)
    ax.scatter(x, y, s=7, facecolor="none", edgecolor=MID, linewidths=0.5)
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    txt = f"n = {s['n']}\nr = {s['r']:.2f}\nbias = {fmt.format(s['bias'])}{unit}"
    if rmse:
        txt += f"\nRMSE = {fmt.format(s['rmse']).lstrip('+')}{unit}"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=6.8, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    light_grid(ax, "both")
    return s


# ---------------------------------------------------------------------------- figures 1-2: skill maps
def fig_skill_map(te, tr, lon, lat, met, num):
    fig = plt.figure(figsize=(7.2, 3.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    v = te[met].to_numpy()
    basin_map(ax, lon, lat, v, 0, 1, f"{met} (clipped at 0)", [0, 0.5, 1.0], below=0, below_label="< 0")
    ax.set_title(f"a  {met} per basin, {TEST}\n    (median {np.nanmedian(v):.2f}, n = {np.isfinite(v).sum()})")
    ax2 = fig.add_subplot(gs[1])
    cdf(ax2, tr[met].to_numpy(), f"train (median {np.nanmedian(tr[met]):.2f})", LIGHT, "--")
    cdf(ax2, v, f"test (median {np.nanmedian(v):.2f})", ACCENT, "-")
    ax2.axvline(0, color=LIGHT, lw=0.6, ls=":", zorder=0)
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel(f"{met} (< -1 drawn at -1)")
    ax2.set_ylabel(f"Fraction of {len(v)} basins")
    ax2.set_title("b  Distribution")
    ax2.legend(loc="upper left", frameon=True, framealpha=1.0, edgecolor="white")
    light_grid(ax2, "both")
    save(fig, f"{PREFIX}_{num:02d}_{met.lower()}_map")


# ---------------------------------------------------------------------------- figures 3-4: ET
def et_monthly(data, exp, seeds):
    sl = slice(data.slice("test").start, data.slice("train").stop)       # WY2002-2014
    et_m, per = [], None
    for s in seeds:
        pred = np.load(RUNS / f"{exp}_s{s}" / "predictions.npz")
        em, per = monthly(pred["ET"], data, sl)
        et_m.append(em)
    mi = month_idx(data, per)
    return np.median(np.stack(et_m), 0), mi, sl                         # [basins, months] mm/d


def rowcorr(a, b, min_n=24):
    out = np.full(a.shape[0], np.nan)
    for i in range(a.shape[0]):
        ok = np.isfinite(a[i]) & np.isfinite(b[i])
        if ok.sum() >= min_n:
            out[i] = np.corrcoef(a[i, ok], b[i, ok])[0, 1]
    return out


def fig_et_corr(data, et_m, mi, lon, lat, num):
    fx, gl = data.et_fluxcom_mmd[:, mi], data.et_gleam_mmd[:, mi]
    rf, rg = rowcorr(fx, et_m), rowcorr(gl, et_m)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.55))
    for ax, r, lab, k in [(axs[0], rf, "FLUXCOM X-BASE", "a"), (axs[1], rg, "GLEAM v4.3a", "b")]:
        basin_map(ax, lon, lat, r, 0.5, 1.0, "r (clipped at 0.5)", [0.5, 0.75, 1.0], below=0.5, below_label="< 0.5")
        ax.set_title(f"{k}  Monthly ET vs {lab}\n    (median r = {np.nanmedian(r):.2f}, n = {np.isfinite(r).sum()})")
    fig.text(0.01, -0.02, "Pearson r of monthly model ET (median of 3 seeds) with the product, WY2002-2014; the seasonal "
             "cycle dominates r. FLUXCOM and GLEAM are model products, not basin observations.", fontsize=6.3, ha="left")
    fig.tight_layout()
    save(fig, f"{PREFIX}_{num:02d}_et_corr_map")
    return dict(r_fluxcom_median=float(np.nanmedian(rf)), r_gleam_median=float(np.nanmedian(rg)),
                frac_r_fluxcom_lt_0_5=float(np.nanmean(rf < 0.5)), frac_r_gleam_lt_0_5=float(np.nanmean(rg < 0.5)))


def fig_et_scatter(data, et_m, mi, sl, num):
    days = data.month_ndays[mi][None, :]
    fx, gl = data.et_fluxcom_mmd[:, mi], data.et_gleam_mmd[:, mi]
    both = np.isfinite(fx) & np.isfinite(gl)                             # same months for every product

    def annual(a):
        a = np.where(both, a, np.nan)
        return np.nansum(a * days, 1) / np.nansum(np.where(both, days, 0), 1) * 365.25

    sim, fxa, gla = annual(et_m), annual(fx), annual(gl)
    P = np.nanmean(data.arr["prcp"][:, sl], 1) * 365.25
    qo = data.arr["q_obs"][:, sl]
    pq = np.where(np.isfinite(qo).mean(1) > 0.9, P - np.nanmean(qo, 1) * 365.25, np.nan)
    sim_full = np.nansum(et_m * days, 1) / days.sum() * 365.25
    lim = (0, 100 * np.ceil(np.nanmax(np.concatenate([sim, fxa, gla, pq, sim_full])) * 1.03 / 100))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.0))
    yl = "Model ET, B2 (mm/yr)"
    res = {"fluxcom": one_to_one(axs[0, 0], fxa, sim, "FLUXCOM X-BASE ET (mm/yr)", yl, "a  Mean annual ET vs FLUXCOM", lim, " mm/yr"),
           "gleam": one_to_one(axs[0, 1], gla, sim, "GLEAM v4.3a ET (mm/yr)", "", "b  Mean annual ET vs GLEAM", lim, " mm/yr"),
           "p_minus_q": one_to_one(axs[1, 0], pq, sim_full, "P - Q observed (mm/yr)", yl, "c  Mean annual ET vs water balance",
                                   lim, " mm/yr")}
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
    save(fig, f"{PREFIX}_{num:02d}_et_scatter")
    return res


# ---------------------------------------------------------------------------- figure 5: hydrographs
CLASSES = [  # (label, selector on attributes)
    ("humid, rain (PET/P <= 0.75)", lambda a: (a.aridity <= 0.75) & (a.frac_snow < 0.3)),
    ("humid, snow (frac_snow >= 0.3)", lambda a: (a.aridity <= 1.0) & (a.frac_snow >= 0.3)),
    ("sub-humid, rain (0.75-1.0)", lambda a: (a.aridity > 0.75) & (a.aridity <= 1.0) & (a.frac_snow < 0.3)),
    ("dry, snow (PET/P > 1, frac_snow >= 0.3)", lambda a: (a.aridity > 1.0) & (a.frac_snow >= 0.3)),
    ("semi-arid, rain (1.0-1.5)", lambda a: (a.aridity > 1.0) & (a.aridity <= 1.5) & (a.frac_snow < 0.3)),
    ("arid, rain (PET/P > 1.5)", lambda a: (a.aridity > 1.5) & (a.frac_snow < 0.3)),
]


def fig_hydrographs(data, q_sim, te, attrs, num):
    sl = slice(data.idx("2002-10-01"), data.idx("2004-09-30") + 1)
    t = data.dates[sl]
    fig, axs = plt.subplots(3, 2, figsize=(7.2, 6.6))
    picks = []
    for ax, (lab, sel) in zip(axs.ravel(), CLASSES):
        ids = attrs.index[sel(attrs).to_numpy()]
        nse = te.loc[ids, "NSE"]
        b = (nse - nse.median()).abs().idxmin()                       # the class-typical basin, not the best one
        i = data.basins.index(b)
        picks.append(dict(cls=lab, basin=b, n_class=len(ids), class_median_NSE=float(nse.median()),
                          NSE=float(te.loc[b, "NSE"]), KGE=float(te.loc[b, "KGE"])))
        ax.plot(t, data.arr["q_obs"][i, sl], color="black", lw=0.9, label="observed")
        ax.plot(t, q_sim[i, sl], color=ACCENT, lw=0.9, label="B2 (median of 3 seeds)")
        ax.set_title(f"{lab}\n{b} {short_name(attrs.loc[b, 'gauge_name'])}", fontsize=7.5)
        ax.text(0.99, 0.97, f"NSE {te.loc[b, 'NSE']:.2f}  KGE {te.loc[b, 'KGE']:.2f}\n(class median NSE {nse.median():.2f}, "
                f"n = {len(ids)})", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_ylabel("Q (mm/d)")
        ax.set_ylim(bottom=0)
        light_grid(ax)
    axs[0, 0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=True, framealpha=0.9, edgecolor="white")
    fig.text(0.01, -0.01, "Test period WY2003-2004 shown. In each climate class the basin whose test NSE is closest to the class "
             "median is shown (typical, not best). NSE/KGE over the full test period WY2002-2005.", fontsize=6.3, ha="left")
    fig.tight_layout()
    save(fig, f"{PREFIX}_{num:02d}_hydrographs")
    return picks


# ---------------------------------------------------------------------------- figure 6: skill vs climate
def fig_skill_climate(te, attrs, num):
    ar, fs = attrs["aridity"].to_numpy(), attrs["frac_snow"].to_numpy()
    edges, labs = [0, 0.75, 1.0, 1.5, 99], ["<= 0.75", "0.75-1.0", "1.0-1.5", "> 1.5"]
    ticklabs = ["<=0.75", "0.75-\n1.0", "1.0-\n1.5", ">1.5"]
    cls = pd.cut(ar, edges, labels=labs)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.25, 0.75, 1.2]})
    ax = axs[0]
    for j, met in enumerate(["NSE", "KGE"]):
        data_ = [np.clip(te[met].to_numpy()[cls == c], -1, 1) for c in labs]
        pos = np.arange(len(labs)) + (j - 0.5) * 0.34
        bp = ax.boxplot(data_, positions=pos, widths=0.28, showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", lw=1.2), whiskerprops=dict(color=MID), capprops=dict(color=MID),
                        boxprops=dict(edgecolor=MID, facecolor="white" if j == 0 else "#cfe0f5"))
    ax.set_xticks(range(len(labs)), ticklabs)
    ax.set_xlabel("Aridity PET/P (CAMELS)")
    ax.set_ylabel("Skill, test (< -1 at -1)")
    ax.set_title("a  By aridity class")
    from matplotlib.patches import Patch
    ax.legend([Patch(facecolor="white", edgecolor=MID), Patch(facecolor="#cfe0f5", edgecolor=MID)], ["NSE", "KGE"],
              loc="lower left")
    for k, c in enumerate(labs):
        ax.text(k, 1.04, f"n={int((cls == c).sum())}", ha="center", fontsize=6.3)
    ax.set_ylim(-1.05, 1.12)
    light_grid(ax)
    ax = axs[1]
    snow = fs >= 0.3
    for j, met in enumerate(["NSE", "KGE"]):
        d = [np.clip(te[met].to_numpy()[~snow], -1, 1), np.clip(te[met].to_numpy()[snow], -1, 1)]
        ax.boxplot(d, positions=np.arange(2) + (j - 0.5) * 0.34, widths=0.28, showfliers=False, patch_artist=True,
                   medianprops=dict(color="black", lw=1.2), whiskerprops=dict(color=MID), capprops=dict(color=MID),
                   boxprops=dict(edgecolor=MID, facecolor="white" if j == 0 else "#cfe0f5"))
    ax.set_xticks([0, 1], [f"rain\nn={(~snow).sum()}", f"snow\nn={snow.sum()}"])
    ax.set_title("b  By snow fraction")
    ax.set_xlabel("frac_snow < / >= 0.3")
    ax.set_ylim(-1.05, 1.12)
    light_grid(ax)
    ax = axs[2]
    v = te["NSE"].to_numpy()
    ax.scatter(ar, np.clip(v, -1, 1), s=6, facecolor="none", edgecolor=MID, linewidths=0.5)
    bins = np.quantile(ar, np.linspace(0, 1, 11))
    mid = [np.median(ar[(ar >= bins[k]) & (ar <= bins[k + 1])]) for k in range(10)]
    med = [np.median(v[(ar >= bins[k]) & (ar <= bins[k + 1])]) for k in range(10)]
    ax.plot(mid, med, color=ACCENT, lw=1.6, marker="o", ms=3, label="decile median")
    log_ticks(ax)
    ax.set_xlabel("Aridity PET/P")
    ax.set_ylabel("NSE, test (< -1 at -1)")
    ax.set_title("c  NSE vs aridity")
    ax.legend(loc="lower left")
    ax.set_ylim(-1.05, 1.0)
    light_grid(ax, "both")
    fig.tight_layout()
    save(fig, f"{PREFIX}_{num:02d}_skill_climate")
    return {f"NSE_median_aridity_{c}": float(np.nanmedian(v[cls == c])) for c in labs}


# ---------------------------------------------------------------------------- figure 7: capacity
def fig_capacity(st, attrs, lon, lat, lai_mean, num):
    cap = st["aSrz_capacity_realized"].to_numpy()
    th = st["theta_cap"].to_numpy()
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.32, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    basin_map(ax, lon, lat, cap, 0, 400, "realized capacity (mm, clipped at 400)", [0, 200, 400])
    ax.set_title(f"a  Realized root-zone storage capacity max(aSrz), WY2002-2014\n    (median {np.nanmedian(cap):.0f} mm)")
    from scipy.stats import spearmanr
    res = {}
    for k, (x, xl, nm, logx) in enumerate([(lai_mean, "Mean LAI 1995-2014 (m2/m2)", "LAI", False),
                                           (attrs["aridity"].to_numpy(), "Aridity PET/P", "aridity", True)]):
        ax = fig.add_subplot(gs[1, k])
        ax.scatter(x, th, s=6, marker="s", facecolor="none", edgecolor=LIGHT, linewidths=0.4, label="structural θcap (Eq. 4)")
        ax.scatter(x, cap, s=6, facecolor="none", edgecolor=ACCENT, linewidths=0.5, label="realized capacity")
        r1, r2 = spearmanr(x, cap, nan_policy="omit")[0], spearmanr(x, th, nan_policy="omit")[0]
        res[f"rho_capreal_{nm}"], res[f"rho_thetacap_{nm}"] = float(r1), float(r2)
        ax.text(0.98, 0.97, f"Spearman ρ\nrealized {r1:+.2f}\nθcap {r2:+.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.5, zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        if logx:
            log_ticks(ax)
        ax.set_xlabel(xl)
        ax.set_ylabel("Capacity (mm)" if k == 0 else "")
        ax.set_title(f"{'bc'[k]}  Capacity vs {nm}")
        light_grid(ax, "both")
    fig.axes[1].legend(loc="upper left", markerscale=2, frameon=True, framealpha=0.9, edgecolor="white")
    save(fig, f"{PREFIX}_{num:02d}_capacity")
    return res


# ---------------------------------------------------------------------------- figure 8: Budyko
def fig_budyko(tr, num):
    x = tr["PET_mm_yr"] / tr["P_mm_yr"]
    xx = np.linspace(0.1, 6, 300)
    fu = 1 + xx - (1 + xx ** 2.6) ** (1 / 2.6)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, y, lab, col, k in [(axs[0], 1 - tr["Qobs_mm_yr"] / tr["P_mm_yr"], "observed 1 - Q/P", INK, "a"),
                               (axs[1], tr["ETsim_mm_yr"] / tr["P_mm_yr"], "B2 ET/P", ACCENT, "b")]:
        ax.plot(xx, np.minimum(xx, 1), color=LIGHT, lw=0.8, ls="--", label="energy / water limit")
        ax.plot(xx, fu, color=LIGHT, lw=0.9, label="Fu, w = 2.6")
        ax.scatter(x, y, s=6, facecolor="none", edgecolor=col, linewidths=0.5, label=lab, zorder=3)
        log_ticks(ax, [0.2, 0.5, 1, 2, 5])
        ax.set_xlabel("Hargreaves PET / P")
        ax.set_title(f"{k}  {'Observed' if k == 'a' else 'Simulated'}, {TRAIN}")
        ax.set_ylim(0, 1.25)
        ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="white")
        light_grid(ax, "both")
    axs[0].set_ylabel("Evaporative index")
    d = (tr["ETsim_mm_yr"] - (tr["P_mm_yr"] - tr["Qobs_mm_yr"])) / tr["P_mm_yr"]
    fig.text(0.01, -0.03, f"Each point is one basin (median of 3 seeds). Simulated minus observed evaporative index: median "
             f"{np.nanmedian(d):+.3f}; above 1 in a = observed Q > P (precipitation undercatch or inflow).", fontsize=6.3)
    fig.tight_layout()
    save(fig, f"{PREFIX}_{num:02d}_budyko")
    return dict(evap_index_diff_median=float(np.nanmedian(d)))


# ---------------------------------------------------------------------------- figure 9: baseflow
def fig_baseflow(te, num):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.65))
    res = {"BFI": one_to_one(axs[0], te["BFI_obs"].to_numpy(), te["BFI_sim"].to_numpy(), "Observed BFI", "Simulated BFI",
                             "a  Baseflow index", (0, 1), fmt="{:+.3f}", rmse=False),
           "k_low": one_to_one(axs[1], te["k_low_obs"].to_numpy(), te["k_low_sim"].to_numpy(), "Observed k_low", "Simulated k_low",
                               "b  Low-flow recession ratio", (0.75, 1.0), fmt="{:+.3f}", rmse=False),
           "rec_b": one_to_one(axs[2], te["rec_b_obs"].to_numpy(), te["rec_b_sim_obsdays"].to_numpy(), "Observed b",
                               "Simulated b (obs. days)", "c  Recession exponent b", (0, 3), fmt="{:+.2f}", rmse=False)}
    fig.text(0.01, -0.04, f"{TEST}; median of 3 seeds per basin. k_low = median Q(t+1)/Q(t) on recession days below Q30 "
             "(1 = no recession); b from -dQ/dt = aQ^b on the observed recession days.", fontsize=6.3)
    fig.tight_layout()
    save(fig, f"{PREFIX}_{num:02d}_baseflow")
    return res


# ---------------------------------------------------------------------------- figure 10: GRACE
def fig_grace(te, lon, lat, num):
    r = te["TWSA_r_grace"].to_numpy()
    fig = plt.figure(figsize=(7.2, 3.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    basin_map(ax, lon, lat, r, 0, 1, "r (clipped at 0)", [0, 0.5, 1.0], below=0, below_label="< 0")
    ax.set_title(f"a  Monthly TWS anomaly vs GRACE, {TEST}\n    (median r = {np.nanmedian(r):.2f})")
    ax2 = fig.add_subplot(gs[1])
    cdf(ax2, r, "B2", ACCENT, "-")
    ax2.set_xlim(-0.5, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("r with GRACE TWSA")
    ax2.set_ylabel(f"Fraction of {np.isfinite(r).sum()} basins")
    ax2.set_title("b  Distribution")
    light_grid(ax2, "both")
    fig.text(0.1, -0.1, "GRACE JPL mascons (~3 deg) are sampled at each basin and shared by neighbouring basins: the values are "
             "not independent\nbasin observations. Model TWS = snow + root zone + fast + slow stores; anomalies vs 2004-2009.",
             fontsize=6.3)
    save(fig, f"{PREFIX}_{num:02d}_grace")
    return dict(r_median=float(np.nanmedian(r)))


# ---------------------------------------------------------------------------- main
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
    basins = list(data.basins)
    attrs = attributes(basins)
    lon, lat = attrs["gauge_lon"].to_numpy(float), attrs["gauge_lat"].to_numpy(float)
    df = pd.read_csv(EVAL / "metrics_basin.csv", dtype={"basin": str})
    df = df[df.exp == a.exp]
    seeds = sorted(df.seed.unique())
    m = df.groupby(["period", "basin"]).median(numeric_only=True)
    te, tr = m.loc["test"].loc[basins], m.loc["train"].loc[basins]
    st = (pd.read_csv(EVAL / "storage_params_closure.csv", dtype={"basin": str}).query("exp == @a.exp")
          .groupby("basin").median(numeric_only=True).loc[basins])

    rows = []
    fig_skill_map(te, tr, lon, lat, "NSE", 1)
    fig_skill_map(te, tr, lon, lat, "KGE", 2)
    for period, t in [("test", te), ("train", tr)]:
        for met in ["NSE", "KGE"]:
            v = t[met].to_numpy()
            rows.append(dict(item=f"{met}_{period}", value=float(np.nanmedian(v)), q25=float(np.nanpercentile(v, 25)),
                             q75=float(np.nanpercentile(v, 75)), frac_gt_0_5=float(np.mean(v > 0.5)),
                             frac_lt_0=float(np.mean(v < 0))))
    for (period, seed), r in df.groupby(["period", "seed"])[["NSE", "KGE", "logNSE"]].median().iterrows():
        rows += [dict(item=f"seed{seed}_{period}_{k}", value=float(r[k])) for k in ["NSE", "KGE", "logNSE"]]
    et_m, mi, sl = et_monthly(data, a.exp, seeds)
    rows += [dict(item=f"ETcorr_{k}", value=v) for k, v in fig_et_corr(data, et_m, mi, lon, lat, 3).items()]
    for k, s in fig_et_scatter(data, et_m, mi, sl, 4).items():
        rows.append(dict(item=f"ET_{k}", **s))
    q = np.median(np.stack([np.load(RUNS / f"{a.exp}_s{s}" / "predictions.npz")["Q"] for s in seeds]), 0)
    for p in fig_hydrographs(data, q, te, attrs, 5):
        rows.append(dict(item=f"hydrograph_{p['basin']}", value=p["NSE"], note=f"{p['cls']}; KGE {p['KGE']:.3f}; "
                         f"class median NSE {p['class_median_NSE']:.3f}; n {p['n_class']}"))
    rows += [dict(item=k, value=v) for k, v in fig_skill_climate(te, attrs, 6).items()]
    rows += [dict(item=k, value=v) for k, v in fig_capacity(st, attrs, lon, lat, data.arr["lai_mean"], 7).items()]
    rows += [dict(item=k, value=v) for k, v in fig_budyko(tr, 8).items()]
    for k, s in fig_baseflow(te, 9).items():
        rows.append(dict(item=f"baseflow_{k}", **s))
    rows += [dict(item=f"GRACE_{k}", value=v) for k, v in fig_grace(te, lon, lat, 10).items()]
    out = pd.DataFrame(rows)
    out.to_csv(EVAL / f"summary_{PREFIX}_{a.exp}.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
