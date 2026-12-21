"""Build the cached, provenance-tracked dataset used by all echo2 experiments.

Output: ``<out>/dataset.npz`` (arrays) and ``<out>/dataset_meta.json`` (dates,
basins, units, sources, availability).  No observation is synthesised: missing
targets stay NaN and gap-filled LAI days are flagged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from shapely.geometry import box

from .netrad import fao56_net_radiation, mj_to_wm2, monthly_adjust_to_reference
from .select_basins import load_camels_attributes

ECHO_ATTR_LST = [
    "p_mean", "pet_mean", "p_seasonality", "frac_snow", "aridity", "high_prec_freq", "high_prec_dur",
    "low_prec_freq", "low_prec_dur", "elev_mean", "slope_mean", "area_gages2", "frac_forest", "lai_max",
    "lai_diff", "gvf_max", "gvf_diff", "dom_land_cover_frac", "dom_land_cover", "root_depth_50",
    "soil_depth_pelletier", "soil_depth_statsgo", "soil_porosity", "soil_conductivity", "max_water_content",
    "sand_frac", "silt_frac", "clay_frac", "geol_1st_class", "glim_1st_class_frac", "geol_2nd_class",
    "glim_2nd_class_frac", "carbonate_rocks_frac", "geol_porostiy", "geol_permeability",
]
CATEGORICAL = ["dom_land_cover", "geol_1st_class", "geol_2nd_class"]
EQUAL_AREA = "ESRI:102039"


# --------------------------------------------------------------------------- readers
def read_daymet(daymet_dir: Path, basin_id: str):
    f = next(daymet_dir.glob(f"*/{basin_id}_lump_cida_forcing_leap.txt"))
    lines = f.read_text().splitlines()
    lat, elev = float(lines[0]), float(lines[1])
    df = pd.read_csv(f, sep=r"\s+", skiprows=3)
    df.index = pd.to_datetime(dict(year=df["Year"], month=df["Mnth"], day=df["Day"]))
    out = pd.DataFrame({
        "prcp": df["prcp(mm/day)"], "tmax": df["tmax(C)"], "tmin": df["tmin(C)"], "srad": df["srad(W/m2)"],
        "dayl": df["dayl(s)"], "vp": df["vp(Pa)"]}, index=df.index)
    return out, lat, elev


def read_usgs(usgs_dir: Path, basin_id: str, area_km2: float) -> pd.Series:
    f = next(usgs_dir.glob(f"*/{basin_id}_streamflow_qc.txt"))
    df = pd.read_csv(f, sep=r"\s+", header=None, names=["b", "y", "m", "d", "q", "flag"])
    idx = pd.to_datetime(dict(year=df.y, month=df.m, day=df.d))
    q = df["q"].where(df["q"] >= 0).to_numpy(float)  # -999 = missing
    q_mm = q * 0.0283168466 * 86400.0 / (area_km2 * 1e6) * 1000.0
    return pd.Series(q_mm, index=idx)


def read_pet(pet_dir: Path, basin_id: str) -> pd.Series:
    df = pd.read_csv(pet_dir / f"{int(basin_id)}.csv")
    return pd.Series(df.iloc[:, 1].to_numpy(float), index=pd.to_datetime(df.iloc[:, 0]))


def read_lai(csv_path: str, basin_ids) -> pd.DataFrame:
    want = {int(b) for b in basin_ids}
    parts = []
    for chunk in pd.read_csv(csv_path, usecols=["basin_id", "date", "lai_mean", "fill_source"], chunksize=2_000_000):
        parts.append(chunk[chunk.basin_id.isin(want)])
    df = pd.concat(parts)
    df["date"] = pd.to_datetime(df["date"])
    return df


# --------------------------------------------------------------------------- grids
def basin_polygons(shp: str, basin_ids) -> gpd.GeoDataFrame:
    g = gpd.read_file(shp, columns=["GAGEID", "geometry"])
    g["basin_id"] = g["GAGEID"].astype(str).str.zfill(8)
    g = g[g.basin_id.isin(set(basin_ids))]
    g["geometry"] = g.buffer(0)
    g = g.dissolve(by="basin_id").reset_index()[["basin_id", "geometry"]]
    return g


def grid_weights(polys_ea: gpd.GeoDataFrame, lat_c: np.ndarray, lon_c: np.ndarray, dlat: float, dlon: float,
                 lon_offset: float = 0.0) -> dict:
    """Area-weighted overlap of each basin with regular lat/lon cells.

    Returns {basin_id: (lat_idx, lon_idx, weights)} with weights summing to 1.
    ``lon_offset`` maps basin longitudes onto the grid convention (360 for 0-360 grids).
    """
    poly_ll = polys_ea.to_crs("EPSG:4326")
    out = {}
    for (_, row), (_, row_ea) in zip(poly_ll.iterrows(), polys_ea.iterrows()):
        minx, miny, maxx, maxy = row.geometry.bounds
        ii = np.where((lat_c + dlat / 2 > miny) & (lat_c - dlat / 2 < maxy))[0]
        jj = np.where((lon_c - lon_offset + dlon / 2 > minx) & (lon_c - lon_offset - dlon / 2 < maxx))[0]
        cells, idx = [], []
        for i in ii:
            for j in jj:
                x0 = lon_c[j] - lon_offset
                cells.append(box(x0 - dlon / 2, lat_c[i] - dlat / 2, x0 + dlon / 2, lat_c[i] + dlat / 2))
                idx.append((i, j))
        cg = gpd.GeoDataFrame(geometry=cells, crs="EPSG:4326").to_crs(polys_ea.crs)
        inter = cg.intersection(row_ea.geometry).area.to_numpy()
        keep = inter > 0
        w = inter[keep] / inter[keep].sum()
        ij = np.array(idx)[keep]
        out[row.basin_id] = (ij[:, 0], ij[:, 1], w)
    return out


def aggregate_fluxcom(raw_dir: str, weights: dict, years) -> pd.DataFrame:
    rows = []
    for y in years:
        f = Path(raw_dir) / f"ET_{y}_050_monthly.nc"
        ds = xr.open_dataset(f)
        et = ds["ET"].values  # mm h-1, monthly mean rate
        times = pd.DatetimeIndex(ds.time.values)
        for b, (ii, jj, w) in weights.items():
            vals = et[:, ii, jj]
            ok = np.isfinite(vals)
            ww = np.where(ok, w[None, :], 0.0)
            denom = ww.sum(1)
            mean_rate = np.where(denom > 0.5, (np.where(ok, vals, 0.0) * ww).sum(1) / np.maximum(denom, 1e-12), np.nan)
            for t, r, cov in zip(times, mean_rate, denom):
                rows.append((b, t + pd.offsets.MonthEnd(0), r * 24.0 * t.days_in_month, cov))
        ds.close()
    return pd.DataFrame(rows, columns=["basin_id", "month", "et_mm_month", "valid_weight"])


def aggregate_monthly_grid(var_dir: Path, var: str, weights: dict, years) -> pd.DataFrame:
    """Area-weighted basin means of a monthly lat/lon product stored as one file per year."""
    rows = []
    for y in years:
        f = next(Path(var_dir).glob(f"{var}_{y}_*.nc"))
        ds = xr.open_dataset(f)
        arr = ds[var].values
        times = pd.DatetimeIndex(ds.time.values)
        for b, (ii, jj, w) in weights.items():
            vals = arr[:, ii, jj]
            ok = np.isfinite(vals)
            ww = np.where(ok, w[None, :], 0.0)
            den = ww.sum(1)
            mean = np.where(den > 0.5, (np.where(ok, vals, 0.0) * ww).sum(1) / np.maximum(den, 1e-12), np.nan)
            rows += [(b, t + pd.offsets.MonthEnd(0), v) for t, v in zip(times, mean)]
        ds.close()
    return pd.DataFrame(rows, columns=["basin_id", "month", "value"])


def aggregate_grace(nc: str, weights: dict, start: str, end: str):
    ds = xr.open_dataset(nc)
    tb = ds["time_bounds"].values
    mid = pd.DatetimeIndex(tb[:, 0] + (tb[:, 1] - tb[:, 0]) / 2)
    sel = (mid >= pd.Timestamp(start)) & (mid <= pd.Timestamp(end))
    lwe = ds["lwe_thickness"].values[sel] * 10.0  # cm -> mm
    mascon = ds["mascon_ID"].values
    months = mid[sel].to_period("M").to_timestamp("M")
    rows, masc = [], {}
    for b, (ii, jj, w) in weights.items():
        series = (lwe[:, ii, jj] * w[None, :]).sum(1)
        for m, v in zip(months, series):
            rows.append((b, m, v))
        ids = mascon[ii, jj]
        uniq = np.unique(ids)
        share = {float(u): float(w[ids == u].sum()) for u in uniq}
        masc[b] = {"dominant_mascon": max(share, key=share.get), "mascon_shares": share}
    ds.close()
    df = pd.DataFrame(rows, columns=["basin_id", "month", "twsa_mm"]).groupby(["basin_id", "month"], as_index=False).mean()
    return df, masc


# --------------------------------------------------------------------------- main build
def build(paths: dict, basin_ids, start: str, end: str, out_dir: Path, lai_stat_window=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(start, end, freq="D")
    months = pd.date_range(dates[0], dates[-1], freq="ME")
    nb, nt, nm = len(basin_ids), len(dates), len(months)
    attrs_all = load_camels_attributes(paths["camels_attr_dir"]).set_index("basin_id")
    attrs = attrs_all.loc[basin_ids]

    F = {k: np.full((nb, nt), np.nan, np.float32) for k in
         ["prcp", "tmean", "tmax", "tmin", "srad", "dayl", "vp", "pet_harg", "rn_fao", "rn", "lai", "lai_observed",
          "q_obs", "swe_obs"]}
    M = {k: np.full((nb, nm), np.nan, np.float32) for k in ["et_fluxcom", "et_gleam", "ei_gleam", "et_transp_gleam",
                                                            "smrz_gleam", "twsa_grace", "sm_esacci", "rn_era5_monthly"]}
    lat_arr, elev_arr = np.zeros(nb), np.zeros(nb)

    era5 = pd.read_parquet(paths["era5_monthly_rad_parquet"])
    era5["basin_id"] = era5["basin_id"].astype(str).str.zfill(8)
    era5["date"] = pd.to_datetime(era5["date"]) + pd.offsets.MonthEnd(0)
    for i, b in enumerate(basin_ids):
        met, lat, elev = read_daymet(Path(paths["daymet_dir"]), b)
        met = met.reindex(dates)
        lat_arr[i], elev_arr[i] = lat, elev
        F["prcp"][i] = met.prcp
        F["tmax"][i], F["tmin"][i] = met.tmax, met.tmin
        F["tmean"][i] = (met.tmax + met.tmin) / 2.0
        F["srad"][i], F["dayl"][i], F["vp"][i] = met.srad, met.dayl, met.vp
        F["pet_harg"][i] = read_pet(Path(paths["pet_dir"]), b).reindex(dates).to_numpy()
        rad = fao56_net_radiation(dates, lat, elev, met.srad, met.dayl, met.tmax, met.tmin, met.vp)
        rn_fao = mj_to_wm2(rad["rn"])
        F["rn_fao"][i] = rn_fao
        ref = era5[era5.basin_id == b].set_index("date")["Rn"]
        M["rn_era5_monthly"][i] = ref.reindex(months).to_numpy()
        F["rn"][i] = monthly_adjust_to_reference(dates, rn_fao, ref)
        area = float(attrs.loc[b, "area_gages2"])
        F["q_obs"][i] = read_usgs(Path(paths["usgs_dir"]), b, area).reindex(dates).to_numpy()

    lai = read_lai(paths["lai_gapfilled_csv"], basin_ids)
    for i, b in enumerate(basin_ids):
        s = lai[lai.basin_id == int(b)].set_index("date")
        F["lai"][i] = s["lai_mean"].reindex(dates).to_numpy()
        F["lai_observed"][i] = (s["fill_source"].reindex(dates) == "observed").astype(float).to_numpy()

    # SWE: the only local basin SWE table (labelled NSIDC-0719) fails a spatial plausibility
    # check (see echo2/data_qa.py); it is quarantined and swe_obs stays NaN.

    def monthly_from_parquet(path, col, key):
        df = pd.read_parquet(path)
        df["basin_id"] = df.basin_id.astype(str).str.zfill(8)
        df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
        for i, b in enumerate(basin_ids):
            M[key][i] = df[df.basin_id == b].groupby("date")[col].mean().reindex(months).to_numpy()

    if paths.get("gleam_raw_dir"):
        g0 = xr.open_dataset(Path(paths["gleam_raw_dir"]) / "E" / "E_2005_GLEAM_v4.3a_MO.nc")
        polys_g = basin_polygons(paths["basin_shapefile"], basin_ids).set_index("basin_id").loc[basin_ids].reset_index()
        w_gl = grid_weights(polys_g.to_crs(EQUAL_AREA), g0.lat.values, g0.lon.values, 0.1, 0.1)
        g0.close()
        gl_years = [y for y in sorted({d.year for d in months}) if y >= 2002]
        for var, key in [("E", "et_gleam"), ("Ei", "ei_gleam"), ("Et", "et_transp_gleam"), ("SMrz", "smrz_gleam")]:
            gdf_v = aggregate_monthly_grid(Path(paths["gleam_raw_dir"]) / var, var, w_gl, gl_years)
            for i, b in enumerate(basin_ids):
                M[key][i] = gdf_v[gdf_v.basin_id == b].set_index("month")["value"].reindex(months).to_numpy()
    else:
        monthly_from_parquet(paths["gleam_parquet"], "et_mm_month", "et_gleam")
    monthly_from_parquet(paths["esacci_parquet"], "surface_sm", "sm_esacci")

    polys = basin_polygons(paths["basin_shapefile"], basin_ids).set_index("basin_id").loc[basin_ids].reset_index()
    polys_ea = polys.to_crs(EQUAL_AREA)
    poly_area_km2 = polys_ea.area.to_numpy() / 1e6
    fx = xr.open_dataset(Path(paths["fluxcom_raw_dir"]) / "ET_2005_050_monthly.nc")
    w_fx = grid_weights(polys_ea, fx.lat.values, fx.lon.values, 0.5, 0.5)
    fx.close()
    years = sorted({d.year for d in months if d.year >= 2001})
    fdf = aggregate_fluxcom(paths["fluxcom_raw_dir"], w_fx, [y for y in years if y <= 2021])
    gr = xr.open_dataset(paths["grace_jpl_nc"])
    w_gr = grid_weights(polys_ea, gr.lat.values, gr.lon.values, 0.5, 0.5, lon_offset=360.0)
    gr.close()
    gdf, mascons = aggregate_grace(paths["grace_jpl_nc"], w_gr, start, end)
    for i, b in enumerate(basin_ids):
        M["et_fluxcom"][i] = fdf[fdf.basin_id == b].set_index("month")["et_mm_month"].reindex(months).to_numpy()
        M["twsa_grace"][i] = gdf[gdf.basin_id == b].set_index("month")["twsa_mm"].reindex(months).to_numpy()

    # ---- static attributes (EcoHydroGrad's 35 CAMELS attributes), normalised with 671-basin statistics
    attr_num = attrs_all[ECHO_ATTR_LST].copy()
    for c in CATEGORICAL:
        attr_num[c] = attr_num[c].astype("category").cat.codes.astype(float)
    mu, sd = attr_num.mean(), attr_num.std().replace(0, 1.0)
    attr_norm = ((attr_num.loc[basin_ids] - mu) / sd).fillna(0.0).to_numpy(np.float32)
    slope_z = ((attrs_all.loc[basin_ids, "slope_mean"] - attrs_all["slope_mean"].mean())
               / attrs_all["slope_mean"].std()).to_numpy(np.float32)

    # ---- LAI statistics: spatiotemporal mean (static, regional parameterisation) and the
    #      per-basin 1st/99th percentiles used to normalise dynamic LAI (Blougouras et al., h()).
    win = lai_stat_window or (start, end)
    wmask = (dates >= pd.Timestamp(win[0])) & (dates <= pd.Timestamp(win[1]))
    lai_mean = np.nanmean(F["lai"][:, wmask], axis=1)
    lai_p01 = np.nanpercentile(F["lai"][:, wmask], 1, axis=1)
    lai_p99 = np.nanpercentile(F["lai"][:, wmask], 99, axis=1)

    doy = dates.dayofyear.to_numpy(float)
    ang = 2.0 * np.pi * (doy - 1.0) / 365.0
    np.savez_compressed(
        out_dir / "dataset.npz",
        **{k: v for k, v in F.items()}, **{k: v for k, v in M.items()},
        sin_doy=np.sin(ang).astype(np.float32), cos_doy=np.cos(ang).astype(np.float32),
        attrs_norm=attr_norm, slope_z=slope_z, lai_mean=lai_mean.astype(np.float32),
        lai_p01=lai_p01.astype(np.float32), lai_p99=lai_p99.astype(np.float32),
        frac_snow=attrs["frac_snow"].to_numpy(np.float32), area_km2=attrs["area_gages2"].to_numpy(np.float32),
        poly_area_km2=poly_area_km2.astype(np.float32), lat=lat_arr.astype(np.float32), elev=elev_arr.astype(np.float32),
    )

    def avail(a, mask=None):
        a = a if mask is None else a[:, mask]
        return float(np.isfinite(a).mean())

    meta = {
        "basin_ids": list(basin_ids),
        "start": start, "end": end, "n_days": nt, "months": [m.strftime("%Y-%m") for m in months],
        "attr_columns": ECHO_ATTR_LST,
        "attr_normalisation": "z-score with mean/std over all 671 CAMELS basins; categorical -> category codes; NaN -> 0",
        "lai_stat_window": list(win),
        "grace_mascons": mascons,
        "units": {
            "prcp": "mm d-1 (Daymet)", "tmean": "degC (Daymet (tmax+tmin)/2)", "pet_harg": "mm d-1 (Hargreaves, EcoHydroGrad legacy)",
            "rn_fao": "W m-2 daily mean, FAO-56 from Daymet srad/dayl/tmax/tmin/vp, albedo 0.23",
            "rn": "W m-2 daily mean, rn_fao shifted to ERA5-Land monthly mean Rn (Caravan-derived)",
            "lai": "m2 m-2, NOAA AVHRR LAI CDR basin mean, random-forest gap-filled", "lai_observed": "1 = CDR observation, 0 = gap-filled",
            "q_obs": "mm d-1 (USGS, -999 -> NaN, area_gages2)", "swe_obs": "UNAVAILABLE: local NSIDC-0719 basin table quarantined (fails plausibility QA); all NaN",
            "et_fluxcom": "mm month-1 (FLUXCOM X-BASE 0.5 deg, area-weighted)", "et_gleam": "mm month-1 (GLEAM 4.3a E, 0.1 deg, area-weighted)", "ei_gleam": "mm month-1 (GLEAM 4.3a interception loss)",
            "et_transp_gleam": "mm month-1 (GLEAM 4.3a transpiration)", "smrz_gleam": "m3 m-3 (GLEAM 4.3a root-zone SM)",
            "twsa_grace": "mm (JPL RL06.3Mv04 CRI, anomaly vs 2004.0-2009.999, area-weighted 0.5 deg cells)",
            "sm_esacci": "m3 m-3 (ESA CCI surface SM, monthly)",
        },
        "availability_fraction": {k: avail(v) for k, v in {**F, **M}.items()},
        "lai_observed_fraction_by_basin": dict(zip(basin_ids, np.nanmean(F["lai_observed"], axis=1).round(3).tolist())),
        "rn_fao_minus_era5_monthly_bias_wm2": float(np.nanmean(
            pd.DataFrame(F["rn_fao"].T, index=dates).resample("ME").mean().to_numpy().T - M["rn_era5_monthly"])),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=str(root / "configs" / "data_paths.yaml"))
    ap.add_argument("--basins", default=str(root / "basin_sets" / "camels32_seed20261220_ids.txt"))
    ap.add_argument("--start", default="1995-10-01")
    ap.add_argument("--end", default="2014-09-30")
    ap.add_argument("--out-dir", default=str(root / "data_cache" / "camels32"))
    args = ap.parse_args()
    paths = yaml.safe_load(open(args.paths))
    ids = [l.strip().zfill(8) for l in open(args.basins) if l.strip()]
    meta = build(paths, ids, args.start, args.end, Path(args.out_dir))
    print(json.dumps({k: meta[k] for k in ["availability_fraction", "rn_fao_minus_era5_monthly_bias_wm2"]}, indent=2))


if __name__ == "__main__":
    main()
