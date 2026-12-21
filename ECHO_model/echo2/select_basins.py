"""Stratified, seeded selection of a representative CAMELS-US basin subset.

Design (documented in docs/experiments_echo2.md):

* Eligibility uses data availability only (never model performance):
  - complete static attributes, no >10 % CAMELS area error,
  - >= ``min_q_frac`` valid daily streamflow in the train and the test window,
  - daily LAI and PET series available.  (The local SWE table is quarantined,
    see echo2/data_qa.py, and is deliberately not used for eligibility.)
* Strata = snow regime (frac_snow >= 0.3) x aridity class (PET/P <= 0.75,
  0.75-1.25, > 1.25) x forest cover (frac_forest >= 0.5).  Twelve cells, of
  which one is empty in CAMELS (humid, snow, non-forest).
* Allocation: square-root allocation (n_h proportional to sqrt(N_h)), at
  least one basin per non-empty cell, largest-remainder rounding to n.
* Within a cell, implicit stratification on log catchment area: the cell is
  sorted by area, split into n_h equal-count bins and one basin is drawn at
  random from each bin.  Geology is not a sampling key; its coverage is
  reported afterwards.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ARIDITY_EDGES = [0.0, 0.75, 1.25, np.inf]
ARIDITY_LABELS = ["humid", "transitional", "arid"]


def load_camels_attributes(attr_dir: str | Path) -> pd.DataFrame:
    attr_dir = Path(attr_dir)
    out = None
    for name in ["clim", "vege", "topo", "geol", "soil", "name"]:
        tbl = pd.read_csv(attr_dir / f"camels_{name}.txt", sep=";", dtype={"gauge_id": str})
        tbl["gauge_id"] = tbl["gauge_id"].str.zfill(8)
        out = tbl if out is None else out.merge(tbl, on="gauge_id", how="outer")
    return out.rename(columns={"gauge_id": "basin_id"})


def _valid_q_fraction(usgs_dir: Path, basin_id: str, windows):
    files = list(usgs_dir.glob(f"*/{basin_id}_streamflow_qc.txt"))
    if not files:
        return [0.0 for _ in windows]
    df = pd.read_csv(files[0], sep=r"\s+", header=None, names=["b", "y", "m", "d", "q", "flag"])
    df["date"] = pd.to_datetime(dict(year=df.y, month=df.m, day=df.d))
    q = df.set_index("date")["q"]
    q = q.where(q >= 0)
    fr = []
    for s, e in windows:
        idx = pd.date_range(s, e, freq="D")
        fr.append(float(q.reindex(idx).notna().mean()))
    return fr


def sqrt_allocation(sizes: pd.Series, n: int) -> pd.Series:
    sizes = sizes[sizes > 0]
    w = np.sqrt(sizes.astype(float))
    raw = n * w / w.sum()
    alloc = np.maximum(1, np.floor(raw)).astype(int)
    alloc = np.minimum(alloc, sizes.values)
    while alloc.sum() < n:
        rem = raw - alloc
        rem[alloc >= sizes.values] = -np.inf
        alloc[int(np.argmax(rem))] += 1
    while alloc.sum() > n:
        rem = raw - alloc
        rem[alloc <= 1] = np.inf
        alloc[int(np.argmin(rem))] -= 1
    return pd.Series(alloc, index=sizes.index)


def select(paths: dict, n: int, seed: int, train_window, test_window, min_q_frac: float):
    attrs = load_camels_attributes(paths["camels_attr_dir"])
    size_err = pd.read_csv(paths["size_error_list"], sep="\t", dtype={"Gauge_ID": str})
    bad_area = set(size_err["Gauge_ID"].str.strip().str.zfill(8))
    need = ["aridity", "frac_snow", "frac_forest", "area_gages2", "slope_mean", "elev_mean",
            "geol_1st_class", "geol_permeability", "p_mean", "pet_mean", "gauge_lat", "gauge_lon"]
    elig = attrs.dropna(subset=need).copy()
    log = {"n_camels": int(len(attrs)), "n_complete_attributes": int(len(elig))}
    elig = elig[~elig.basin_id.isin(bad_area)]
    log["n_after_area_error_filter"] = int(len(elig))
    pet_ids = {p.stem.zfill(8) for p in Path(paths["pet_dir"]).glob("*.csv")}
    lai_ids = set(pd.read_csv(paths["lai_gapfilled_csv"], usecols=["basin_id"], dtype={"basin_id": str}).basin_id.str.zfill(8).unique())
    elig = elig[elig.basin_id.isin(pet_ids & lai_ids)]
    log["n_after_pet_lai_filter"] = int(len(elig))
    usgs = Path(paths["usgs_dir"])
    fr = np.array([_valid_q_fraction(usgs, b, [train_window, test_window]) for b in elig.basin_id])
    elig["q_valid_frac_train"], elig["q_valid_frac_test"] = fr[:, 0], fr[:, 1]
    elig = elig[(elig.q_valid_frac_train >= min_q_frac) & (elig.q_valid_frac_test >= min_q_frac)].copy()
    log["n_eligible"] = int(len(elig))

    elig["snow_regime"] = np.where(elig.frac_snow >= 0.3, "snow", "rain")
    elig["aridity_class"] = pd.cut(elig.aridity, ARIDITY_EDGES, labels=ARIDITY_LABELS).astype(str)
    elig["forest_class"] = np.where(elig.frac_forest >= 0.5, "forest", "nonforest")
    elig["stratum"] = elig.snow_regime + "|" + elig.aridity_class + "|" + elig.forest_class
    sizes = elig.groupby("stratum").size()
    alloc = sqrt_allocation(sizes, n)

    rng = np.random.default_rng(seed)
    chosen = []
    for stratum in sorted(alloc.index):
        k = int(alloc[stratum])
        cell = elig[elig.stratum == stratum].sort_values("area_gages2").reset_index(drop=True)
        bins = np.array_split(np.arange(len(cell)), k)
        for b in bins:
            chosen.append(cell.iloc[int(rng.choice(b))])
    sel = pd.DataFrame(chosen).sort_values("basin_id").reset_index(drop=True)
    strata_tbl = pd.DataFrame({"population_eligible": sizes, "allocated": alloc}).fillna(0).astype(int)
    return sel, elig, strata_tbl, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=str(Path(__file__).resolve().parents[1] / "configs" / "data_paths.yaml"))
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--train", nargs=2, default=["2005-10-01", "2014-09-30"])
    ap.add_argument("--test", nargs=2, default=["2001-10-01", "2005-09-30"])
    ap.add_argument("--min-q-frac", type=float, default=0.9)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "basin_sets"))
    args = ap.parse_args()
    paths = yaml.safe_load(open(args.paths))
    sel, elig, strata, log = select(paths, args.n, args.seed, tuple(args.train), tuple(args.test), args.min_q_frac)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"camels{args.n}_seed{args.seed}"
    keep = ["basin_id", "gauge_name", "gauge_lat", "gauge_lon", "area_gages2", "elev_mean", "slope_mean",
            "aridity", "p_mean", "pet_mean", "frac_snow", "frac_forest", "lai_max", "lai_diff",
            "dom_land_cover", "geol_1st_class", "geol_permeability", "geol_porostiy", "carbonate_rocks_frac",
            "soil_depth_pelletier", "root_depth_50", "snow_regime", "aridity_class", "forest_class", "stratum",
            "q_valid_frac_train", "q_valid_frac_test"]
    sel[keep].to_csv(out / f"{tag}_attributes.csv", index=False)
    (out / f"{tag}_ids.txt").write_text("\n".join(sel.basin_id) + "\n")
    strata.to_csv(out / f"{tag}_strata.csv")
    elig[["basin_id", "stratum", "aridity", "frac_snow", "frac_forest", "area_gages2", "geol_1st_class"]].to_csv(
        out / f"{tag}_eligible_population.csv", index=False)
    summary = {
        "seed": args.seed, "n": args.n, "train_window": args.train, "test_window": args.test,
        "min_q_valid_fraction": args.min_q_frac, "filters": log,
        "selection_uses_model_performance": False,
        "geology_selected": sel.geol_1st_class.value_counts().to_dict(),
        "geology_population": elig.geol_1st_class.value_counts().to_dict(),
        "area_km2_selected_quantiles": sel.area_gages2.quantile([0, .25, .5, .75, 1]).round(1).tolist(),
        "area_km2_population_quantiles": elig.area_gages2.quantile([0, .25, .5, .75, 1]).round(1).tolist(),
    }
    (out / f"{tag}_selection_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(strata)


if __name__ == "__main__":
    main()
