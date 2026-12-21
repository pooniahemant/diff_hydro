"""Publication figures (white background, black text, grayscale + one accent; identity also by line style/marker).

python -m echo2.figures -> results/echo2/figures/*.png|pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import Camels32

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "echo2" / "eval"
RUNS = ROOT / "results" / "echo2" / "runs"
FIG = ROOT / "results" / "echo2" / "figures"
INK, MID, LIGHT, ACCENT = "#1a1a1a", "#5e5e5e", "#8c8c8c", "#257de0"
STYLE = {  # experiment -> (colour, linestyle, marker)
    "A": (LIGHT, "-", "o"), "B": (MID, "--", "s"), "C_pet": (MID, ":", "^"), "C": (INK, "-.", "D"), "D": (ACCENT, "-", "v"),
    "A_zero": (LIGHT, ":", "o"), "A_v2": (LIGHT, "--", "x"), "B_smooth": (MID, "-", "+"), "B_direct": (MID, "-.", "s"),
    "B_drift": (MID, ":", "s"), "B_zero": (MID, (0, (1, 3)), "s"), "D_et": (ACCENT, "--", "v"), "D_tws": (ACCENT, ":", "v"),
    "B2": (ACCENT, "-", "o"), "B_n1": (INK, ":", "^"), "B_gw1": (INK, "--", "v"), "B_ak": (ACCENT, "-", "o"),
    "B_int": (LIGHT, ":", "+"), "B_wp": (LIGHT, "--", "D"),
}
CV_DIR = ROOT / "results" / "echo2" / "cv"
NEW = "B_ak"                      # B2 = the B_ak configuration (EXPERIMENTS.md section 4)
LABEL = {"B_ak": "B2 (= B_ak)"}
MAIN = ["A", "B", "C_pet", "C", "D"]
ABL = ["A", "A_zero", "A_v2", "B", "B_smooth", "B_direct", "B_drift", "B_zero"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "axes.edgecolor": "black", "axes.linewidth": 0.8, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "font.family": "DejaVu Sans", "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def exps_present(df, wanted):
    return [e for e in wanted if e in set(df["exp"])]


def basin_median(df, period="test", cols=None):
    d = df[df.period == period] if "period" in df else df
    return d.groupby(["exp", "basin"])[cols].median(numeric_only=True).reset_index()


def light_grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------- figures
def fig_cdf(df):
    m = basin_median(df, cols=["NSE", "KGE", "logNSE"])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, met, lab in zip(axs, ["NSE", "KGE", "logNSE"], ["NSE", "KGE", "NSE of log Q"]):
        for e in exps_present(m, MAIN):
            v = np.sort(m[m.exp == e][met].clip(lower=-1).values)
            c, ls, _ = STYLE[e]
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls, label=e)
        ax.set_xlim(-1, 1)
        ax.set_xlabel(lab)
        light_grid(ax, "both")
    axs[0].set_ylabel("Fraction of 32 basins")
    axs[0].legend(loc="upper left", handlelength=2.6)
    fig.suptitle("Discharge skill, test WY2002-2005 (median over seeds per basin; values < -1 drawn at -1)", x=0.01,
                 ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig01_cdf_skill")


def fig_paired(df):
    m = basin_median(df, cols=["NSE", "logNSE", "FLV", "PBIAS"])
    pairs = [("B", "A"), ("C_pet", "B"), ("C", "B"), ("D", "C")]
    pairs = [p for p in pairs if p[0] in set(m.exp) and p[1] in set(m.exp)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    rng = np.random.default_rng(0)
    for ax, met in zip(axs, ["NSE", "logNSE"]):
        for j, (a, b) in enumerate(pairs):
            x = m[m.exp == a].set_index("basin")[met]
            y = m[m.exp == b].set_index("basin")[met]
            d = (x - y).dropna().clip(-0.5, 0.5)
            ax.scatter(j + rng.uniform(-0.15, 0.15, len(d)), d, s=10, color=MID, edgecolor="white", linewidth=0.4, zorder=3)
            ax.hlines(np.median(d), j - 0.3, j + 0.3, color=ACCENT, lw=2, zorder=4)
            ax.text(j, 0.53, f"{(d > 0).sum()}/{len(d)} up", ha="center", fontsize=6.5)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(pairs)), [f"{a} - {b}" for a, b in pairs])
        ax.set_ylim(-0.55, 0.6)
        ax.set_ylabel(f"Delta {met}")
        light_grid(ax)
    axs[0].set_title("Paired basin differences, test (median: blue bar; clipped at +/-0.5)")
    save(fig, "fig02_paired_differences")


def fig_hydrographs(data, preds, basins):
    fig, axs = plt.subplots(len(basins), 2, figsize=(7.2, 1.9 * len(basins)), gridspec_kw={"width_ratios": [2.2, 1]})
    sl = slice(data.idx("2002-10-01"), data.idx("2004-09-30") + 1)
    t = data.dates[sl]
    for r, (b, lab) in enumerate(basins):
        i = data.basins.index(b)
        for c, logy in enumerate([False, True]):
            ax = axs[r, c]
            ax.plot(t, data.arr["q_obs"][i, sl], color="black", lw=1.0, label="observed")
            for e in ["A", "B", "D"]:
                if e in preds:
                    col, ls, _ = STYLE[e]
                    ax.plot(t, preds[e]["Q"][i, sl], color=col, ls=ls, lw=0.9, label=e)
            ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m"))
            if logy:
                ax.set_yscale("log")
                ax.set_ylim(bottom=max(1e-3, np.nanmin(data.arr["q_obs"][i, sl][data.arr["q_obs"][i, sl] > 0]) * 0.3))
            ax.set_ylabel("Q (mm/d)")
            ax.tick_params(axis="x", labelsize=6.5)
            if c == 0:
                ax.set_title(f"{b}  {lab}")
    axs[0, 0].legend(loc="upper left", ncol=4)
    fig.tight_layout()
    save(fig, "fig03_hydrographs")


def fig_et(df, data, preds):
    m = basin_median(df, cols=["ET_anomNSE_fluxcom", "ET_r_fluxcom", "ET_bias_fluxcom_mm_yr", "Ei_bias_gleam_mm_yr"])
    ex = exps_present(m, MAIN)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, met, lab in zip(axs, ["ET_r_fluxcom", "ET_bias_fluxcom_mm_yr", "Ei_bias_gleam_mm_yr"],
                            ["r, monthly ET vs FLUXCOM", "ET bias vs FLUXCOM (mm/yr)", "Interception bias vs GLEAM Ei (mm/yr)"]):
        vals = [m[m.exp == e][met].dropna().values for e in ex]
        bp = ax.boxplot(vals, widths=0.55, patch_artist=True, showfliers=False)
        for k, e in enumerate(ex):
            bp["boxes"][k].set(facecolor="white", edgecolor=STYLE[e][0] if e == "D" else INK)
            bp["medians"][k].set(color=ACCENT if e == "D" else INK, lw=1.6)
        for k, v in enumerate(vals):
            ax.scatter(np.full(len(v), k + 1) + np.random.default_rng(k).uniform(-0.12, 0.12, len(v)), v, s=5, color=LIGHT, zorder=3)
        ax.set_xticks(range(1, len(ex) + 1), ex)
        ax.set_title(lab, fontsize=7.5)
        if "bias" in met:
            ax.axhline(0, color="black", lw=0.7)
        light_grid(ax)
    # observed reference: FLUXCOM - (P - Q)
    tr = df[(df.period == "test") & (df.exp == ex[0])].groupby("basin").median(numeric_only=True)
    ref = np.median(tr["ETfluxcom_mm_yr"] - (tr["P_mm_yr"] - tr["Qobs_mm_yr"]))
    axs[1].axhline(-ref, color=ACCENT, lw=0.8, ls=":")
    axs[1].text(len(ex) + 0.45, -ref, "(P-Q) - FLUXCOM,\nobserved median", fontsize=6, va="top", ha="right", color="black")
    fig.tight_layout()
    save(fig, "fig04_et_evaluation")


def huc2(b):
    return b[:2]


def fig_twsa(data, preds):
    groups = {}
    for i, b in enumerate(data.basins):
        groups.setdefault(huc2(b), []).append(i)
    groups = {k: v for k, v in groups.items() if len(v) >= 3}
    keys = sorted(groups)
    fig, axs = plt.subplots(len(keys), 1, figsize=(7.2, 1.5 * len(keys)), sharex=True)
    axs = np.atleast_1d(axs)
    per = data.months
    sl = (per >= pd.Period("2002-04", "M")) & (per <= pd.Period("2014-09", "M"))
    ref = np.array([(p.year >= 2004) & (p.year <= 2009) for p in per])
    w_area = data.arr["area_km2"]
    for ax, k in zip(axs, keys):
        idx = groups[k]
        w = w_area[idx] / w_area[idx].sum()
        g = np.nansum(data.twsa[idx][:, sl] * w[:, None], 0)
        g[np.all(~np.isfinite(data.twsa[idx][:, sl]), 0)] = np.nan
        x = per[sl].to_timestamp()
        ax.plot(x, g, color="black", lw=1.0, marker="o", ms=1.8, label="GRACE (basin-sampled mascons)")
        for e in ["A", "B", "D"]:
            if e not in preds:
                continue
            tws = pd.DataFrame(preds[e]["TWS"].T, index=data.dates).resample("ME").mean().T.to_numpy()
            an = tws - tws[:, ref].mean(1, keepdims=True)
            s = (an[idx][:, sl] * w[:, None]).sum(0)
            col, ls, _ = STYLE[e]
            ax.plot(x, s, color=col, ls=ls, lw=1.1, label=e)
        ax.set_ylabel("TWSA (mm)")
        ax.set_title(f"HUC2 region {k}: {len(idx)} basins, area-weighted", fontsize=7.5)
        light_grid(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=4, bbox_to_anchor=(0.0, 0.975))
    fig.text(0.01, 0.995, "TWSA: GRACE mascon values sampled at the basins vs model storage anomalies (2004-2009 reference); "
             "a regional consistency check, not basin-scale validation", fontsize=6.5, va="top")
    save(fig, "fig05_twsa_regional")


def fig_capacity(st, df):
    ex = exps_present(st, ["A", "B", "B_direct", "C_pet", "C", "D"])
    m = st.groupby(["exp", "basin"]).median(numeric_only=True).reset_index()
    attrs = pd.read_csv(ROOT / "basin_sets" / "camels32_seed20261220_attributes.csv", dtype={"basin_id": str}).rename(columns={"basin_id": "gauge_id"})
    attrs["basin"] = attrs["gauge_id"].str.zfill(8)
    m = m.merge(attrs[["basin", "aridity", "frac_forest", "frac_snow"]], on="basin", how="left")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    vals = [m[m.exp == e]["theta_cap"].dropna().values for e in ex]
    bp = axs[0].boxplot(vals, widths=0.55, showfliers=False, patch_artist=True)
    for k, e in enumerate(ex):
        bp["boxes"][k].set(facecolor="white")
        bp["medians"][k].set(color=ACCENT if e == "D" else INK, lw=1.6)
        axs[0].scatter(np.full(len(vals[k]), k + 1) + np.random.default_rng(k).uniform(-0.12, 0.12, len(vals[k])),
                       vals[k], s=5, color=LIGHT, zorder=3)
    axs[0].set_xticks(range(1, len(ex) + 1), ex, fontsize=6.5)
    axs[0].set_ylabel("theta_cap (mm)")
    axs[0].set_title("Structural capacity")
    light_grid(axs[0])
    for e in [x for x in ["A", "B", "D"] if x in ex]:
        d = m[m.exp == e]
        col, _, mk = STYLE[e]
        axs[1].scatter(d["theta_cap"], d["aSrz_capacity_realized"], s=14, color=col, marker=mk, label=e,
                       edgecolor="white", linewidth=0.3)
        axs[2].scatter(d["aridity"], d["aSrz_capacity_realized"], s=14, color=col, marker=mk, label=e,
                       edgecolor="white", linewidth=0.3)
    lim = np.nanmax(m["theta_cap"]) * 1.05
    axs[1].plot([0, lim], [0, lim], color="black", lw=0.7, ls=":")
    axs[1].set_xlabel("theta_cap (mm)")
    axs[1].set_ylabel("Realized aSrz capacity (mm), Eq. 2")
    axs[1].set_title("Realized vs structural")
    axs[1].legend(loc="upper left")
    axs[2].set_xlabel("Aridity PET/P (CAMELS)")
    axs[2].set_title("Realized capacity vs aridity")
    for a in axs[1:]:
        light_grid(a, "both")
    fig.tight_layout()
    save(fig, "fig06_rootzone_capacity")


def fig_budyko(df):
    t = df[df.period == "train"].groupby(["exp", "basin"]).median(numeric_only=True).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    x = np.linspace(0.05, 5, 200)
    fu = 1 + x - (1 + x ** 2.6) ** (1 / 2.6)
    for ax, dem, lab in zip(axs, ["PET_mm_yr", "Rn_lambda_mm_yr"], ["Hargreaves PET / P", "(Rn / lambda) / P"]):
        ax.plot(x, np.minimum(x, 1), color=LIGHT, lw=0.8, ls="--")
        ax.plot(x, fu, color=LIGHT, lw=0.8, label="Fu, w = 2.6")
        o = t[t.exp == t.exp.iloc[0]]
        ax.scatter(o[dem] / o["P_mm_yr"], 1 - o["Qobs_mm_yr"] / o["P_mm_yr"], s=16, facecolor="white", edgecolor="black",
                   label="observed 1 - Q/P", zorder=3)
        for e in [x_ for x_ in ["A", "D"] if x_ in set(t.exp)]:
            d = t[t.exp == e]
            col, _, mk = STYLE[e]
            ax.scatter(d[dem] / d["P_mm_yr"], d["ETsim_mm_yr"] / d["P_mm_yr"], s=12, color=col, marker=mk, label=f"{e} ET/P",
                       zorder=4)
        ax.set_xscale("log")
        ax.set_xlabel(lab)
        ax.set_ylabel("Evaporative index")
        ax.set_ylim(0, 1.15)
        light_grid(ax, "both")
    axs[0].legend(loc="upper left")
    axs[0].set_title("Budyko space, training WY2006-2014")
    fig.tight_layout()
    save(fig, "fig07_budyko")


def fig_closure(st):
    ex = exps_present(st, ABL + ["C_pet", "C", "D"])
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for k, e in enumerate(ex):
        d = st[st.exp == e]
        v = np.abs(d["closure_unrouted_mm"].values) + 1e-9
        ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=6,
                   color=ACCENT if e in ("A", "A_zero") else MID, zorder=3)
        if "v1_process_residual_abs_sum_mm" in d and d["v1_process_residual_abs_sum_mm"].notna().any():
            pass
    ax.set_yscale("log")
    ax.set_xticks(range(len(ex)), ex, fontsize=7)
    ax.set_ylabel("|P - ET - Q - dS| over 19 yr (mm)")
    ax.set_title("Water-balance closure before routing (blue: EcoHydroGrad v1)")
    light_grid(ax)
    save(fig, "fig08_closure")


def fig_lowflow(df):
    m = basin_median(df, cols=["LowFlowBias", "rec_b_sim", "rec_b_obs", "spell_mean_sim", "spell_mean_obs", "BFI_sim", "BFI_obs"])
    m["rec_b_err"] = m["rec_b_sim"] - m["rec_b_obs"]
    m["spell_ratio"] = m["spell_mean_sim"] / m["spell_mean_obs"].replace(0, np.nan)
    m["BFI_err"] = m["BFI_sim"] - m["BFI_obs"]
    ex = exps_present(m, MAIN)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    for ax, met, lab, ref in zip(axs, ["LowFlowBias", "rec_b_err", "spell_ratio", "BFI_err"],
                                 ["Q bias on obs. low-flow days (%)", "Recession b: sim - obs", "Low-flow spell length sim/obs",
                                  "BFI: sim - obs"],
                                 [0, 0, 1, 0]):
        vals = [m[m.exp == e][met].replace([np.inf, -np.inf], np.nan).dropna().values for e in ex]
        bp = ax.boxplot(vals, widths=0.55, showfliers=False, patch_artist=True)
        for k, e in enumerate(ex):
            bp["boxes"][k].set(facecolor="white")
            bp["medians"][k].set(color=ACCENT if e == "D" else INK, lw=1.6)
        ax.axhline(ref, color="black", lw=0.7)
        ax.set_xticks(range(1, len(ex) + 1), ex, fontsize=6.5)
        ax.set_title(lab, fontsize=7)
        light_grid(ax)
    fig.tight_layout()
    save(fig, "fig09_lowflow_recession")


def fig_memory(st, data, preds):
    ex = exps_present(st, ["B", "B_drift", "B_zero", "B_smooth", "C", "D"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.6]})
    vals = [st[st.exp == e].groupby("basin")["slow_store_timescale_d"].median().dropna().values / 365.25 for e in ex]
    bp = axs[0].boxplot(vals, widths=0.55, showfliers=True, patch_artist=True,
                        flierprops=dict(marker="o", markersize=2, markerfacecolor=LIGHT, markeredgecolor=LIGHT))
    for k, e in enumerate(ex):
        bp["boxes"][k].set(facecolor="white")
        bp["medians"][k].set(color=ACCENT if e in ("B_drift", "B_zero") else INK, lw=1.6)
    axs[0].set_yscale("log")
    axs[0].set_xticks(range(1, len(ex) + 1), ex, fontsize=6.5, rotation=30)
    axs[0].set_ylabel("Slow-store e-folding time 1/k_s (yr)")
    axs[0].set_title("Groundwater memory")
    light_grid(axs[0])
    # example: slow-store storage of the basin with the longest median timescale in B
    if "B" in preds:
        b = st[st.exp == "B"].groupby("basin")["slow_store_timescale_d"].median().idxmax()
        i = data.basins.index(b)
        for e in [x for x in ["B", "B_drift", "B_zero"] if x in preds]:
            col = {"B": INK, "B_drift": ACCENT, "B_zero": LIGHT}[e]
            ls = {"B": "-", "B_drift": "--", "B_zero": ":"}[e]
            axs[1].plot(data.dates, preds[e]["S_GW"][i], color=col, ls=ls, lw=1.0, label=e)
        axs[1].set_ylabel("Slow store (mm)")
        axs[1].set_title(f"Slow-store storage, basin {b}")
        axs[1].legend(loc="center right")
        light_grid(axs[1])
    fig.tight_layout()
    save(fig, "fig10_memory")


def fig_gradients():
    f = ROOT / "results" / "echo2" / "tests" / "gradient_audit.json"
    if not f.exists():
        return
    g = json.loads(f.read_text())
    q = g["v1"]["q_loss"]
    keys = [k for k in q if k.startswith("theta:")] + ["dynHead_out:sq", "dynHead_out:etgam", "dynHead_out:partition",
                                                       "dynHead_out:cfmax", "lstmdyn", "lgAttr"]
    v = np.array([q[k] for k in keys])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(keys))
    axs[0].barh(y, np.where(v > 0, v, np.nan), color=MID, height=0.6)
    for k in np.where(v == 0)[0]:
        axs[0].text(1e-4, k, "0 (no effect)", va="center", fontsize=6, color="black")
    axs[0].set_yticks(y, [k.replace("theta:", "") for k in keys], fontsize=6.5)
    axs[0].set_xscale("log")
    axs[0].set_xlim(5e-5, 10)
    axs[0].invert_yaxis()
    axs[0].set_xlabel("sum |dL_Q/dW| of weights feeding each output (one batch)")
    axs[0].set_ylim(len(keys) - 0.3, -0.7)
    axs[0].set_title("EcoHydroGrad v1: what reaches the discharge loss")
    v2 = g["v2"]["D"] if "D" in g["v2"] else g["v2"]["B"]
    k2 = [k for k in v2 if k not in ("staticFeat", "compWeightBias")]
    axs[1].barh(np.arange(len(k2)), [v2[k] for k in k2], color=ACCENT, height=0.6)
    axs[1].set_yticks(np.arange(len(k2)), k2, fontsize=6.5)
    axs[1].set_xscale("log")
    axs[1].invert_yaxis()
    axs[1].set_xlabel("sum |dL_Q/du| per parameter (one batch)")
    axs[1].set_title("EcoHydroGrad v2 (Exp. C/D): every parameter")
    for a in axs:
        light_grid(a, "x")
    fig.tight_layout()
    save(fig, "fig11_gradient_audit")


def fig_sensitivity():
    f = EVAL / "sensitivity_oat.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    runs = list(dict.fromkeys(s["run"]))
    cols = ["Q_mean_rel", "ET_mean_rel", "Q5_rel", "TWS_std_rel", "SA_mean_rel", "baseflow_acf12"]
    labs = ["mean Q", "mean ET", "Q5", "TWSA amplitude", "mean S_a", "baseflow ACF(12 mo)"]
    fig, axs = plt.subplots(1, len(runs), figsize=(2.6 * len(runs), 3.0), squeeze=False)
    for ax, r in zip(axs[0], runs):
        t = s[s.run == r].groupby("param")[cols].mean()
        im = ax.imshow(t.values, cmap="Greys", vmin=0, vmax=0.25, aspect="auto")
        ax.set_yticks(range(len(t)), t.index, fontsize=6.5)
        ax.set_xticks(range(len(cols)), labs, rotation=60, ha="right", fontsize=6.5)
        ax.set_title("B2 (= B_ak), s1" if r == "B_ak_s1" else r)
        for (a, b), val in np.ndenumerate(t.values):
            if val >= 0.05:
                ax.text(b, a, f"{val:.2f}", ha="center", va="center", fontsize=5.5, color="white" if val > 0.15 else "black")
    fig.colorbar(im, ax=axs[0].tolist(), shrink=0.7, label="median |relative change| (ACF: absolute)")
    save(fig, "fig12_sensitivity")


def fig_multioutput(df):
    """Water-balance trade-off of the multi-output constraint: D-type runs minus C, per basin (test period)."""
    t = df[df.period == "test"].groupby(["exp", "basin"]).median(numeric_only=True).reset_index()
    if "C" not in set(t.exp):
        return
    c = t[t.exp == "C"].set_index("basin")
    ex = [e for e in ["D_et", "D_tws", "D"] if e in set(t.exp)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    lim = 0
    for e in ex:
        d = t[t.exp == e].set_index("basin").loc[c.index]
        dx, dy = d["ETsim_mm_yr"] - c["ETsim_mm_yr"], d["Qsim_mm_yr"] - c["Qsim_mm_yr"]
        col, _, mk = STYLE[e]
        mk = {"D_et": "^", "D_tws": "s", "D": "o"}[e]
        fc = {"D_et": "white", "D_tws": LIGHT, "D": ACCENT}[e]
        axs[0].scatter(dx, dy, s=16, marker=mk, facecolor=fc, edgecolor=INK, linewidth=0.5, label=f"{e} - C", zorder=3)
        lim = max(lim, np.nanmax(np.abs(np.r_[dx, dy])))
    lim *= 1.1
    axs[0].plot([-lim, lim], [lim, -lim], color="black", lw=0.7, ls=":")
    axs[0].text(lim * 0.45, -lim * 0.62, "dQ = -dET", fontsize=6.5)
    axs[0].axhline(0, color=LIGHT, lw=0.5)
    axs[0].axvline(0, color=LIGHT, lw=0.5)
    axs[0].set_xlabel("Change in simulated ET (mm/yr)")
    axs[0].set_ylabel("Change in simulated Q (mm/yr)")
    axs[0].set_title("Multi-output constraint vs C (test)")
    axs[0].legend(loc="upper right")
    rows = ["C"] + ex
    mets = [("NSE", "Q\nNSE"), ("PBIAS", "Q bias\n(%)"), ("ET_bias_fluxcom_mm_yr", "ET bias vs\nFLUXCOM\n(mm/yr)"),
            ("ET_anomNSE_fluxcom", "ET\nanomaly\nNSE"), ("TWSA_r_grace", "TWSA r\n(GRACE)")]
    tab = np.array([[np.nanmedian(t[t.exp == e][m]) for m, _ in mets] for e in rows])
    axs[1].axis("off")
    cell = [[f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}" for v in r] for r in tab]
    tb = axs[1].table(cellText=cell, rowLabels=rows, colLabels=[l for _, l in mets], loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(6.5)
    tb.scale(1, 1.5)
    for (r_, c_), cl in tb.get_celld().items():
        cl.set_edgecolor("#cccccc")
        if r_ == 0:
            cl.set_text_props(fontweight="bold")
            cl.set_height(cl.get_height() * 3.0)
    axs[1].set_title("Basin medians, test WY2002-2005 (seed 1-3 pooled)")
    fig.tight_layout()
    save(fig, "fig13_multioutput_tradeoff")


def fig_stage2_baseflow(st, df, data, preds, new=NEW):
    """Stage 2: parallel-aquifer artefact in B and its removal."""
    m = basin_median(df, cols=["k_low_sim", "k_low_obs", "LowFlowBias", "rec_b_sim_obsdays", "rec_b_obs"])
    ex = exps_present(m, ["A", "B", new])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axs[0]
    order = np.argsort([np.median(1 / preds["B"]["param_KS"][i]) for i in range(data.nb)]) if "B" in preds else range(data.nb)
    for x, i in enumerate(order):
        for e, mk, col, dx in [("B", "o", LIGHT, -0.15), (new, "D", ACCENT, 0.15)]:
            if e not in preds:
                continue
            ks, w = preds[e]["param_KS"][i], preds[e]["weights"][i]
            ax.scatter(np.full(len(ks), x + dx), 1 / ks / 365.25, s=6 + 40 * w, marker=mk, facecolor="none" if e == "B" else col,
                       edgecolor=col, lw=0.7, label=LABEL.get(e, e) if x == 0 else None)
    ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlabel("32 basins (sorted by B's median 1/k_s)")
    ax.set_ylabel("Slow-store time scale 1/k_s (yr)")
    ax.set_title("a  Slow store of each component")
    ax.legend(loc="upper left", title="marker size = weight", title_fontsize=6.5, frameon=True, framealpha=1.0,
              edgecolor="white", markerscale=0.8)
    light_grid(ax)
    ax = axs[1]
    for e in ex:
        g = m[m.exp == e]
        c, _, mk = STYLE[e]
        ax.scatter(g["k_low_obs"], g["k_low_sim"], s=12, marker=mk, facecolor="none" if e != new else c, edgecolor=c, lw=0.8,
                   label=LABEL.get(e, e))
    lo = 0.85
    ax.plot([lo, 1], [lo, 1], color="black", lw=0.7)
    ax.set_xlim(lo, 1)
    ax.set_ylim(lo, 1)
    ax.set_xlabel("Observed low-flow recession ratio")
    ax.set_ylabel("Simulated")
    ax.set_title("b  Q(t+1)/Q(t) below Q30")
    ax.legend(loc="lower right")
    light_grid(ax, "both")
    ax = axs[2]
    vals = [m[m.exp == e]["LowFlowBias"].clip(-100, 400).values for e in ex]
    bp = ax.boxplot(vals, widths=0.55, showfliers=False, patch_artist=True)
    for k, e in enumerate(ex):
        bp["boxes"][k].set(facecolor="white")
        bp["medians"][k].set(color=ACCENT if e == new else INK, lw=1.6)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(range(1, len(ex) + 1), [LABEL.get(e, e).replace(" (", "\n(") for e in ex], fontsize=6.5)
    ax.set_title("c  Q bias on obs. low-flow days (%)")
    light_grid(ax)
    fig.tight_layout()
    save(fig, "fig14_stage2_baseflow")


def fig_round1(df):
    """Stage 2, round 1: paired per-basin differences of each single change relative to B (test period)."""
    from scipy.stats import wilcoxon
    t = df[df.period == "test"].groupby(["exp", "basin"]).median(numeric_only=True)
    t["abs_klow_err"] = (t["k_low_sim"] - t["k_low_obs"]).abs()
    t["abs_b_err"] = (t["rec_b_sim_obsdays"] - t["rec_b_obs"]).abs()
    t["abs_Ei_bias_gleam"] = t["Ei_bias_gleam_mm_yr"].abs()
    variants = [e for e in ["B_n1", "B_gw1", "B_ak", "B_int", "B_wp"] if e in t.index.get_level_values(0)]
    panels = [("NSE", "NSE", 1), ("KGE", "KGE", 1), ("logNSE", "NSE log Q", 1),
              ("abs_b_err", "Recession b\nerror", -1), ("abs_klow_err", "Low-flow\nrecession error", -1),
              ("abs_Ei_bias_gleam", "|E_i bias| vs\nGLEAM (mm/yr)", -1)]
    fig, axs = plt.subplots(1, len(panels), figsize=(7.2, 2.3), sharey=True)
    for ax, (met, lab, sign) in zip(axs, panels):
        for k, e in enumerate(variants):
            d = (t.loc[e][met] - t.loc["B"][met]).dropna()
            q25, q50, q75 = np.percentile(d, [25, 50, 75])
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            better = sign * q50 > 0
            col = ACCENT if (p < 0.05 and better) else (INK if p < 0.05 else LIGHT)
            ax.plot([q25, q75], [k, k], color=col, lw=1.2)
            ax.plot(q50, k, marker="o", ms=4.5, color=col, mfc=col if p < 0.05 else "white")
        ax.axvline(0, color="black", lw=0.7)
        ax.set_title(lab, fontsize=6.8)
        ax.tick_params(axis="x", labelsize=6)
        light_grid(ax, "x")
    axs[0].set_yticks(range(len(variants)), variants)
    axs[0].invert_yaxis()
    fig.text(0.01, -0.06, "Paired difference to B per basin (median and IQR; 32 basins; test WY2002-2005). Skill panels: higher is better; "
             "error panels: lower is better.\nFilled: Wilcoxon p < 0.05. Blue: significant improvement; black: significant deterioration; "
             "grey: not significant.", fontsize=6.5, ha="left")
    fig.tight_layout()
    save(fig, "fig16_stage2_round1")


def fig_cv(new=NEW):
    f = EVAL / "cv_metrics_basin.csv"
    if not f.exists():
        return
    cv = pd.read_csv(f, dtype={"basin": str})
    m = cv.groupby(["exp", "basin"]).median(numeric_only=True).reset_index()
    ex = exps_present(m, ["B", new])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, met, lab, ttl in zip(axs[:2], ["NSE", "logNSE"], ["NSE", "NSE of log Q"], ["a  NSE", "b  NSE of log Q"]):
        for e in ex:
            v = np.sort(m[m.exp == e][met].clip(lower=-1).values)
            c, ls, _ = STYLE[e]
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls, label=LABEL.get(e, e))
        ax.set_xlim(-0.5, 1)
        ax.set_xlabel(lab)
        ax.set_title(ttl)
        light_grid(ax, "both")
    axs[0].set_ylabel("Fraction of 32 basins")
    axs[0].legend(loc="upper left")
    fig.text(0.01, -0.03, "Pooled out-of-sample record WY1997-2014: each 6-year block simulated by the fold model that did not "
             "train on it (median over 2 seeds per basin).", fontsize=6.5, ha="left")
    ax = axs[2]
    for k, e in enumerate(ex):   # seed-mean of 32-basin medians (the discharge convention of RESULTS.md)
        med = [cv[cv.exp == e].groupby("seed")[f"NSE_fold{j}"].median().mean() for j in range(3)]
        c, _, mk = STYLE[e]
        ax.plot(np.arange(3) + (k - 0.5) * 0.15, med, marker=mk, ls="none", color=c, label=LABEL.get(e, e))
    ax.set_xticks(range(3), ["WY1997-\n2002", "WY2003-\n2008", "WY2009-\n2014"], fontsize=6.5)
    ax.set_ylabel("Median NSE on held-out block\n(seed mean)")
    ax.set_ylim(0.5, 0.8)
    ax.set_xlim(-0.5, 2.5)
    ax.legend(loc="lower right")
    ax.set_title("c  Per held-out block")
    light_grid(ax)
    fig.tight_layout()
    save(fig, "fig15_cv")


def load_preds(exps, seed=1):
    out = {}
    for e in exps:
        f = RUNS / f"{e}_s{seed}" / "predictions.npz"
        if f.exists():
            out[e] = dict(np.load(f))
    return out


def main():
    data = Camels32()
    df = pd.read_csv(EVAL / "metrics_basin.csv", dtype={"basin": str})
    st = pd.read_csv(EVAL / "storage_params_closure.csv", dtype={"basin": str})
    preds = load_preds(["A", "B", "B_drift", "B_zero", "C", "D", NEW])
    attrs = pd.read_csv(ROOT / "basin_sets" / "camels32_seed20261220_attributes.csv", dtype={"basin_id": str}).rename(columns={"basin_id": "gauge_id"})
    attrs["gauge_id"] = attrs["gauge_id"].str.zfill(8)
    a = attrs.set_index("gauge_id")
    pick = []
    for lab, cond in [("humid rain", (a.frac_snow < 0.3) & (a.aridity <= 0.75)),
                      ("arid rain", (a.frac_snow < 0.3) & (a.aridity > 1.25)),
                      ("snow", a.frac_snow >= 0.3)]:
        c = a[cond].sort_values("area_gages2")
        pick.append((c.index[len(c) // 2], lab))
    fig_cdf(df)
    fig_paired(df)
    fig_hydrographs(data, preds, pick)
    fig_et(df, data, preds)
    fig_twsa(data, preds)
    fig_capacity(st, df)
    fig_budyko(df)
    fig_closure(st)
    fig_lowflow(df)
    fig_memory(st, data, preds)
    fig_gradients()
    fig_sensitivity()
    fig_multioutput(df)
    if NEW in preds:
        fig_stage2_baseflow(st, df, data, preds)
    fig_round1(df)
    fig_cv()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
