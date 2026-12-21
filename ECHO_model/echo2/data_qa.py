"""Reproducible data-quality checks behind the data decisions of the echo2 experiments.

Writes ``<cache>/data_qa_report.json``.  Checks:
1. SWE table plausibility (basin-mean SWE vs CAMELS snow fraction, 671 basins).
2. LAI: share of NOAA-CDR observed days vs gap-filled days, per period.
3. Net radiation: FAO-56 (Daymet) vs ERA5-Land monthly, by season.
4. Long-term water balance: FLUXCOM / GLEAM ET vs P - Q (observed), per basin.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .select_basins import load_camels_attributes


def swe_plausibility(swe_parquet: str, attr_dir: str) -> dict:
    s = pd.read_parquet(swe_parquet)
    s["basin_id"] = s.basin_id.astype(str).str.zfill(8)
    stats = s.groupby("basin_id").swe_mm.agg(["mean", "max", "count"])
    attrs = load_camels_attributes(attr_dir).set_index("basin_id")
    j = stats.join(attrs[["frac_snow", "elev_mean", "gauge_lat", "gauge_lon"]]).dropna(subset=["mean"])
    top = j.sort_values("mean", ascending=False).head(5)
    return {
        "n_basins_in_table": int(s.basin_id.nunique()),
        "n_basins_with_any_value": int(len(j)),
        "spearman_mean_swe_vs_frac_snow": float(j["mean"].corr(j.frac_snow, method="spearman")),
        "spearman_mean_swe_vs_elevation": float(j["mean"].corr(j.elev_mean, method="spearman")),
        "largest_mean_swe_basins": top[["mean", "max", "frac_snow", "gauge_lat", "gauge_lon"]].round(3).reset_index().to_dict("records"),
        "decision": "QUARANTINED: basin-mean SWE is negatively related to snow fraction and maximal in low-snow "
                    "Arizona basins, which indicates a basin-to-grid mapping error. Not used as a target or "
                    "for evaluation; raw NSIDC-0719 data must be re-aggregated before SWE can be used.",
    }


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=str(root / "configs" / "data_paths.yaml"))
    ap.add_argument("--cache", default=str(root / "data_cache" / "camels32"))
    args = ap.parse_args()
    paths = yaml.safe_load(open(args.paths))
    cache = Path(args.cache)
    d = np.load(cache / "dataset.npz")
    meta = json.loads((cache / "dataset_meta.json").read_text())
    dates = pd.date_range(meta["start"], meta["end"], freq="D")
    months = pd.date_range(dates[0], dates[-1], freq="ME")
    rep = {"swe": swe_plausibility(paths["swe_parquet"], paths["camels_attr_dir"])}

    obs = pd.DataFrame(d["lai_observed"].T, index=dates)
    lai = pd.DataFrame(d["lai"].T, index=dates)
    periods = {"spinup": ("1995-10-01", "2001-09-30"), "test": ("2001-10-01", "2005-09-30"),
               "train": ("2005-10-01", "2014-09-30")}
    gap_len = []
    for c in obs.columns:
        o = obs[c].to_numpy()
        run = 0
        for v in o:
            if v < 0.5:
                run += 1
            elif run:
                gap_len.append(run)
                run = 0
    rep["lai"] = {
        "observed_fraction": {k: float(obs.loc[a:b].to_numpy().mean()) for k, (a, b) in periods.items()},
        "gap_length_days_quantiles_p50_p90_p99_max": np.percentile(gap_len, [50, 90, 99, 100]).tolist(),
        "nan_days_total": int((~np.isfinite(lai.to_numpy())).sum()),
        "nan_dates": sorted({str(x.date()) for x in lai.index[(~np.isfinite(lai.to_numpy())).any(1)]}),
        "note": "Gap-filled values come from a random forest dominated by linear interpolation of CDR "
                "observations (feature importance 0.84). NaN days are linearly interpolated in the loader.",
    }

    rnf = pd.DataFrame(d["rn_fao"].T, index=dates).resample("ME").mean().to_numpy().T
    era = d["rn_era5_monthly"]
    seasons = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
    rep["net_radiation_fao56_vs_era5land"] = {
        s: {"bias_wm2": float(np.nanmean(rnf[:, np.isin(months.month, m)] - era[:, np.isin(months.month, m)])),
            "pearson_r": float(np.corrcoef(rnf[:, np.isin(months.month, m)].ravel(), era[:, np.isin(months.month, m)].ravel())[0, 1])}
        for s, m in seasons.items()}

    # long-term water balance over WY2002-2014 where all are available
    sel_d = (dates >= "2001-10-01") & (dates <= "2014-09-30")
    sel_m = (months >= "2001-10-31") & (months <= "2014-09-30")
    p = np.nansum(d["prcp"][:, sel_d], 1) / 13.0
    q = np.nanmean(d["q_obs"][:, sel_d], 1) * 365.25
    fx = np.nanmean(d["et_fluxcom"][:, sel_m], 1) * 12.0
    gl = np.nanmean(d["et_gleam"][:, sel_m], 1) * 12.0
    pet = np.nansum(d["pet_harg"][:, sel_d], 1) / 13.0
    rep["water_balance_wy2002_2014"] = pd.DataFrame({
        "basin_id": meta["basin_ids"], "P_mm_yr": p, "Q_mm_yr": q, "P_minus_Q": p - q, "ET_fluxcom": fx,
        "ET_gleam": gl, "PET_hargreaves": pet, "fluxcom_minus_PminusQ": fx - (p - q),
        "runoff_ratio": q / p}).round(1).to_dict("records")
    wb = pd.DataFrame(rep["water_balance_wy2002_2014"])
    rep["water_balance_summary"] = {
        "median_fluxcom_minus_PminusQ_mm_yr": float(wb.fluxcom_minus_PminusQ.median()),
        "median_gleam_minus_PminusQ_mm_yr": float((wb.ET_gleam - wb.P_minus_Q).median()),
        "n_basins_fluxcom_exceeds_P": int((wb.ET_fluxcom > wb.P_mm_yr).sum()),
    }
    (cache / "data_qa_report.json").write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps({k: rep[k] for k in ["lai", "net_radiation_fao56_vs_era5land", "water_balance_summary"]}, indent=2))
    print(json.dumps({k: v for k, v in rep["swe"].items() if k != "largest_mean_swe_basins"}, indent=2))


if __name__ == "__main__":
    main()
