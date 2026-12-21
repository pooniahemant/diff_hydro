# Data for the 32-basin experiments

Build: `python -m echo2.data_build`, then `python -m echo2.data_qa`. Output: `data_cache/camels32/{dataset.npz, dataset_meta.json, data_qa_report.json}`. Local paths are in `configs/data_paths.yaml`.

## Basin selection (`echo2/select_basins.py`)

* **Eligibility.** Start from the 671 CAMELS basins and drop the 66 in `basin_size_errors_10_percent.txt` (605 left). Then require complete attributes, Hargreaves PET, NOAA CDR LAI, and at least 90 % valid discharge in both the training and the test period. This leaves 560 basins.
* **Strata.** Snow regime (frac_snow ≥ 0.3) × aridity class (≤ 0.75, 0.75–1.25, > 1.25) × forest (frac_forest ≥ 0.5).
* **Allocation and draw.** Basins are allocated to strata in proportion to √(stratum size), with at least one per non-empty stratum. Inside each stratum, basins are drawn systematically across area classes. The seed is 20261220. Model skill was not used.
* **Outputs.** `basin_sets/camels32_seed20261220_{ids.txt, attributes.csv, strata.csv, eligible_population.csv, selection_summary.json}`. The sample has 23 rain-dominated and 9 snow basins in 10 strata. Aridity ranges from 0.31 to 2.45, area from 16 to 25 800 km² (median 332 km²), frac_snow from 0 to 0.75 and frac_forest from 0 to 1. The sample covers 9 first-order geology classes; 11 basins are siliciclastic sedimentary.

## Variables

| Variable | Source and processing | Coverage in cache (1995-10-01 … 2014-09-30) |
|---|---|---|
| P, T_mean, T_max, T_min, srad, dayl, vp | CAMELS Daymet basin means | complete |
| PET | Hargreaves, as used by EcoHydroGrad (`pet_harg/daymet`) | complete |
| Rn | FAO-56 from Daymet, monthly additive adjustment to ERA5-Land monthly Rn (approximation A-1, EQUATIONS.md §4) | complete |
| LAI_t | NOAA CDR AVHRR LAI basin means, random-forest gap-filled (existing project product). 64 remaining NaN basin-days are linearly interpolated in time. | see below |
| Q | USGS daily discharge (cfs) → mm d⁻¹ with `area_gages2`; −999 → NaN | ≥ 96.5 % per basin; the local CAMELS copy ends on 2014-09-30 |
| ET (evaluation; D target) | FLUXCOM X-BASE monthly 0.5°, re-aggregated with exact polygon–cell overlap weights | 2001-01 onwards |
| ET, E_i, E_t, SM_rz (evaluation) | GLEAM v4.3a monthly 0.1°, re-aggregated the same way | 2002 onwards |
| TWSA (evaluation; D target) | GRACE/GRACE-FO JPL RL06.3Mv04 CRI mascons, cell-area-weighted over each basin polygon. The dominant mascon and mascon shares are stored. | 2002-04 onwards, with GRACE gaps |
| SWE | **not available**, see below | – |

## Missing or deficient data

1. **SWE.** The local basin table `basin_daily_swe_1996_2020.parquet` (labelled NSIDC-0719, UA 4 km) fails plausibility checks. Basin-mean SWE correlates *negatively* with snow fraction (Spearman −0.56, 410 basins). The largest mean SWE, 247 mm, occurs at 09480000 in Arizona (frac_snow 0.01). Gulf-coast basins show 94–117 mm, while alpine Colorado and Utah basins show 33–54 mm. This points to a basin-to-grid mapping error. The table is quarantined: SWE is neither a target nor an evaluation variable, and the download inventory lists "UA 4 km SWE: missing". **Any earlier SWE validation in this project that used this table should be re-checked.** Requirement: re-aggregate the raw NSIDC-0719 grids to the CAMELS polygons.
2. **Daily ERA5-Land net radiation.** The Caravan links in `raw_data/ECO_HYBRID/ECO_INPUTS_2020/caravan` point to an archived directory that no longer exists. Only monthly ERA5-Land Rn is available, hence approximation A-1. Requirement: Caravan `surface_net_solar_radiation_mean` + `surface_net_thermal_radiation_mean` for the CAMELS basins.
3. **LAI.** GIMMS LAI4g, the product used by B26, is not available locally. The NOAA CDR product has only 25–30 % observed days in the period: the median gap is 2 days, the 90th percentile gap 10 days, and the longest single gap 3097 days in one basin. The remaining days are random-forest gap-filled, and the model's most important feature (importance 0.84) is linear interpolation of the CDR. **About 70 % of the daily LAI driving h() and interception in C and D is therefore smoothed or interpolated rather than observed.** No LAI values were created beyond this existing product. Requirement: GIMMS LAI4g (1982–2020) or MODIS MCD15A3H (2002 onwards).
4. **Discharge period.** USGS data end on 2014-09-30 locally, which forces the common period WY1996–2014 (B26: 1996–2020). The training period is WY2006–2014. The test period, WY2002–2005, precedes it because FLUXCOM starts in 2001 and GRACE in 2002.
5. **Precipitation bias.** For WY2002–2014 the median of FLUXCOM ET − (P − Q) is −89 mm yr⁻¹ (GLEAM: −96 mm yr⁻¹). In 11532500 (Smith River, CA), Q exceeds Daymet P (2026 vs 2003 mm yr⁻¹). Basins 13240000 and 11237500 have runoff ratios of 0.84 and 0.65 with ET products ≫ P − Q. Daymet undercatch in mountain basins means a closed model must underestimate Q or ET there. ET therefore enters the D loss only as anomalies (EXPERIMENTS.md).
6. **GRACE scale.** The 32 basins range from 16 to 25 800 km² (median 332 km²), while a JPL mascon covers about 3° × 3° (≈ 10⁵ km²). The 32 basins fall in 28 distinct dominant mascons. GRACE values are basin-*sampled* mascon values, not basin observations. In D, each mascon carries a loss weight of one in total. Evaluation is grouped by HUC2 region and presented as a consistency check only.
