"""Daily net radiation for CAMELS basins (approximation; see docs/equations_echo2.md, A-1).

The ERA5-Land daily net radiation used by Blougouras et al. (2026) is not available
locally (the Caravan time-series files are archived), but monthly ERA5-Land net
radiation is.  We therefore

1. estimate daily net radiation from Daymet shortwave radiation, day length,
   Tmax/Tmin and vapour pressure with the FAO-56 procedure (Allen et al., 1998,
   Eqs. 21, 23-25, 37-39), using a fixed albedo of 0.23, and
2. impose the ERA5-Land monthly mean by an additive monthly correction
   Rn_day = Rn_FAO,day + (Rn_ERA5,month - mean_month(Rn_FAO)).

Step 2 restores snow-albedo and cloud effects at the monthly scale, which the
fixed-albedo FAO-56 estimate misses; daily variability comes from Daymet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SIGMA_MJ = 4.903e-9  # MJ K-4 m-2 day-1
GSC = 0.0820  # MJ m-2 min-1
LAMBDA_MJ_PER_KG = 2.45


def extraterrestrial_radiation(lat_deg: float, doy: np.ndarray) -> np.ndarray:
    phi = np.deg2rad(lat_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return 24.0 * 60.0 / np.pi * GSC * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))


def fao56_net_radiation(dates: pd.DatetimeIndex, lat_deg: float, elev_m: float, srad_wm2, dayl_s, tmax_c, tmin_c,
                        vp_pa, albedo: float = 0.23) -> dict:
    """Return daily FAO-56 radiation terms in MJ m-2 day-1."""
    doy = dates.dayofyear.to_numpy(dtype=float)
    rs = np.asarray(srad_wm2, float) * np.asarray(dayl_s, float) / 1e6  # Daymet srad is a daylight-period mean
    ra = extraterrestrial_radiation(lat_deg, doy)
    rso = (0.75 + 2e-5 * elev_m) * ra
    ea_kpa = np.asarray(vp_pa, float) / 1000.0
    tk4 = ((np.asarray(tmax_c, float) + 273.16) ** 4 + (np.asarray(tmin_c, float) + 273.16) ** 4) / 2.0
    rel = np.clip(np.divide(rs, rso, out=np.ones_like(rs), where=rso > 0), 0.3, 1.0)
    rnl = SIGMA_MJ * tk4 * (0.34 - 0.14 * np.sqrt(np.clip(ea_kpa, 0.0, None))) * (1.35 * rel - 0.35)
    rns = (1.0 - albedo) * rs
    return {"rs": rs, "ra": ra, "rso": rso, "rns": rns, "rnl": rnl, "rn": rns - rnl}


def mj_to_wm2(x):
    return np.asarray(x) * 1e6 / 86400.0


def monthly_adjust_to_reference(dates: pd.DatetimeIndex, rn_daily_wm2: np.ndarray, ref_monthly: pd.Series) -> np.ndarray:
    """Additively shift daily values so each calendar-month mean equals ``ref_monthly``.

    ``ref_monthly`` is indexed by month-end timestamps (W m-2).  Months without a
    reference value are left unchanged.
    """
    s = pd.Series(rn_daily_wm2, index=dates)
    key = dates.to_period("M")
    mean_m = s.groupby(key).transform("mean")
    ref = ref_monthly.copy()
    ref.index = pd.DatetimeIndex(ref.index).to_period("M")
    ref_d = pd.Series(key, index=dates).map(ref)
    shift = (ref_d - mean_m).fillna(0.0)
    return (s + shift).to_numpy()
