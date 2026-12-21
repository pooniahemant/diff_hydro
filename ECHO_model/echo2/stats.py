"""Paired basin-level comparisons and summary tables used in docs/echo2/RESULTS.md.

python -m echo2.stats -> results/echo2/eval/{paired_tests.csv, experiment_table_test.csv, storage_table.csv}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "echo2" / "eval"
ORDER = ["A", "A_zero", "A_v2", "B", "B_smooth", "B_direct", "B_drift", "B_drift_strong", "B_zero", "C_pet", "C", "D_et",
         "D_tws", "D", "B_n1", "B_gw1", "B_ak", "B_int", "B_wp"]
PAIRS = [("B", "A"), ("A", "A_zero"), ("B", "A_v2"), ("A_v2", "A"), ("C_pet", "B"), ("C", "B"), ("C", "C_pet"),
         ("D", "C"), ("D_et", "C"), ("D_tws", "C"), ("B_drift", "B"), ("B_drift_strong", "B"), ("B_zero", "B"),
         ("B_direct", "B"), ("B_smooth", "B"),
         # stage 2 (EXPERIMENTS.md section 4)
         ("B_n1", "B"), ("B_gw1", "B"), ("B_ak", "B"), ("B_int", "B"), ("B_wp", "B"), ("B_gw1", "B_n1"), ("B_ak", "A")]   # B2 = B_ak
METRICS = ["NSE", "KGE", "logNSE", "NSE_monthly", "PBIAS", "LowFlowBias", "ET_r_fluxcom", "ET_anomNSE_fluxcom",
           "ET_bias_fluxcom_mm_yr", "Ei_bias_gleam_mm_yr", "TWSA_r_grace",
           # stage 2: distances to the observations (smaller = better) and independent ET checks
           "abs_klow_err", "abs_b_err", "abs_LowFlowBias", "abs_BFI_err", "abs_Ei_bias_gleam", "ET_anomNSE_gleam",
           "ET_r_gleam"]


def main():
    df = pd.read_csv(EVAL / "metrics_basin.csv", dtype={"basin": str})
    st = pd.read_csv(EVAL / "storage_params_closure.csv", dtype={"basin": str})
    t = df[df.period == "test"].groupby(["exp", "basin"]).median(numeric_only=True)
    t["abs_klow_err"] = (t["k_low_sim"] - t["k_low_obs"]).abs()
    t["abs_b_err"] = (t["rec_b_sim_obsdays"] - t["rec_b_obs"]).abs()
    t["abs_LowFlowBias"] = t["LowFlowBias"].abs()
    t["abs_BFI_err"] = (t["BFI_sim"] - t["BFI_obs"]).abs()
    t["abs_Ei_bias_gleam"] = t["Ei_bias_gleam_mm_yr"].abs()
    rows = []
    for a, b in PAIRS:
        if a not in t.index.get_level_values(0) or b not in t.index.get_level_values(0):
            continue
        for m in METRICS:
            d = (t.loc[a][m] - t.loc[b][m]).dropna()
            p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
            rows.append(dict(pair=f"{a}-{b}", metric=m, median_diff=float(np.median(d)), n_up=int((d > 0).sum()),
                             n=len(d), wilcoxon_p=float(p)))
    pd.DataFrame(rows).to_csv(EVAL / "paired_tests.csv", index=False)
    cols = ["NSE", "KGE", "logNSE", "NSE_monthly", "PBIAS", "LowFlowBias", "rec_b_sim", "rec_b_obs", "rec_b_sim_obsdays",
            "k_low_sim", "k_low_obs", "abs_klow_err", "Q05_ratio", "dry_frac_sim", "dry_frac_obs", "BFI_sim", "BFI_obs",
            "spell_mean_sim", "spell_mean_obs", "ET_r_fluxcom", "ET_anomNSE_fluxcom", "ET_bias_fluxcom_mm_yr",
            "Ei_bias_gleam_mm_yr", "ET_anomNSE_gleam", "TWSA_r_grace", "TWSA_amp_sim_mm", "TWSA_amp_grace_mm"]
    tab = t.groupby("exp")[cols].median().reindex([e for e in ORDER if e in t.index.get_level_values(0)])
    seeds = df[df.period == "test"].groupby(["exp", "seed"])[["NSE", "KGE", "logNSE"]].median().groupby("exp").agg(["min", "max", "mean"])
    tab = tab.join(seeds.set_axis([f"{a}_seedmedian_{b}" for a, b in seeds.columns], axis=1))
    tab.round(4).to_csv(EVAL / "experiment_table_test.csv")
    s = st.groupby(["exp", "basin"]).median(numeric_only=True)
    stab = s.groupby("exp")[["theta_cap", "aSrz_capacity_realized", "aSrz_mean", "slow_store_timescale_d", "AK", "WP",
                             "EFMAX", "VEG", "C_INT", "INSC", "carry_b_sim", "carry_b_obs", "closure_unrouted_mm",
                             "routing_transit_end_mm", "KS_spread_log10", "slow_store_timescale_median_d", "AK_min"]].median()
    stab["frac_basins_slow_gt_1yr"] = s.groupby("exp")["slow_store_timescale_d"].apply(lambda x: float(np.mean(x > 365)) if x.notna().any() else np.nan)
    stab["max_abs_closure_mm"] = st.groupby("exp")["closure_unrouted_mm"].apply(lambda x: float(np.abs(x).max()))
    attrs = pd.read_csv(ROOT / "basin_sets" / "camels32_seed20261220_attributes.csv", dtype={"basin_id": str}).set_index("basin_id")
    lai = dict(zip(__import__("json").loads((ROOT / "data_cache/camels32/dataset_meta.json").read_text())["basin_ids"],
                   np.load(ROOT / "data_cache/camels32/dataset.npz")["lai_mean"]))
    for e in stab.index:
        x = s.loc[e]
        stab.loc[e, "rho_capreal_laimean"] = spearmanr(x["aSrz_capacity_realized"], [lai[b] for b in x.index])[0]
        stab.loc[e, "rho_capreal_aridity"] = spearmanr(x["aSrz_capacity_realized"], attrs.loc[x.index, "aridity"])[0]
        stab.loc[e, "rho_carry_b_sim_obs"] = spearmanr(x["carry_b_sim"], x["carry_b_obs"])[0]
    stab.reindex([e for e in ORDER if e in stab.index]).round(4).to_csv(EVAL / "storage_table.csv")
    print(tab.round(3).to_string())
    print(stab.round(3).to_string())


if __name__ == "__main__":
    main()
