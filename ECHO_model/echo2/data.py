"""Loader for the 32-basin cache built by ``data_build.py``.

Periods (identical for every experiment):
  spin-up  1995-10-01 .. 2001-09-30  (forcing only; recycled to initialise states)
  test     2001-10-01 .. 2005-09-30  (WY2002-2005; never used for training or model selection)
  train    2005-10-01 .. 2014-09-30  (WY2006-2014)
The test period precedes the training period because FLUXCOM X-BASE ET starts
in 2001 and GRACE in 2002-04, and USGS discharge in the local CAMELS copy ends 2014-09-30.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PERIODS = {
    "spinup": ("1995-10-01", "2001-09-30"),
    "test": ("2001-10-01", "2005-09-30"),
    "train": ("2005-10-01", "2014-09-30"),
}
# Blocked cross-validation (fixed, contiguous 6-water-year blocks; Q is complete in WY1996-2014).  Fold k
# trains on the other two blocks and is evaluated on block k.  The state cache still runs over the
# whole record, but it uses forcing only, so no test-block discharge enters training.
CV_BLOCKS = [("1996-10-01", "2002-09-30"), ("2002-10-01", "2008-09-30"), ("2008-10-01", "2014-09-30")]
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data_cache" / "camels32"


def _interp_time(a):
    out = a.copy()
    x = np.arange(a.shape[1])
    for i in range(a.shape[0]):
        bad = ~np.isfinite(out[i])
        if bad.any() and (~bad).any():
            out[i, bad] = np.interp(x[bad], x[~bad], out[i, ~bad])
    return out


class Camels32:
    def __init__(self, cache_dir=DEFAULT_CACHE):
        cache_dir = Path(cache_dir)
        d = np.load(cache_dir / "dataset.npz")
        self.meta = json.loads((cache_dir / "dataset_meta.json").read_text())
        self.arr = {k: d[k] for k in d.files}
        self.basins = list(self.meta["basin_ids"])
        self.nb = len(self.basins)
        self.dates = pd.date_range(self.meta["start"], self.meta["end"], freq="D")
        self.nt = len(self.dates)
        self.months = pd.PeriodIndex(self.meta["months"], freq="M")
        self.day_month = np.searchsorted(self.months.to_timestamp().values, self.dates.values, side="right") - 1
        self.month_first = np.array([np.argmax(self.day_month == m) for m in range(len(self.months))])
        self.month_ndays = np.bincount(self.day_month, minlength=len(self.months))
        # LAI: 64 basin-days missing in the CDR product -> linear interpolation in time (no new information)
        lai = _interp_time(self.arr["lai"].astype(np.float64)).astype(np.float32)
        p01, p99 = self.arr["lai_p01"][:, None], self.arr["lai_p99"][:, None]
        self.lai = lai
        self.lai_n = np.clip((lai - p01) / np.maximum(p99 - p01, 1e-3), 0.0, 1.0).astype(np.float32)
        # monthly observations, converted to mm/d where they are fluxes
        self.et_fluxcom_mmd = self.arr["et_fluxcom"] / self.month_ndays[None, :]
        self.et_gleam_mmd = self.arr["et_gleam"] / self.month_ndays[None, :]
        self.ei_gleam_mmd = self.arr["ei_gleam"] / self.month_ndays[None, :]
        self.twsa = self.arr["twsa_grace"]
        # EcoHydroGrad v1 z-score statistics of (P, T, PET) over the training period (used only by the v1 adapter)
        tr = self.slice("train")
        s = np.stack([self.arr["prcp"][:, tr], self.arr["tmean"][:, tr], self.arr["pet_harg"][:, tr]], -1).reshape(-1, 3)
        self.v1_norm = (np.nanmean(s, 0).astype(np.float32), np.nanstd(s, 0).astype(np.float32))
        mascon = {b: v["dominant_mascon"] for b, v in self.meta["grace_mascons"].items()}
        self.mascon = np.array([mascon[b] for b in self.basins])
        counts = pd.Series(self.mascon).value_counts()
        self.mascon_weight = np.array([1.0 / counts[m] for m in self.mascon], dtype=np.float32)

    # ------------------------------------------------------------------ indices
    def idx(self, date):
        return int(self.dates.get_loc(pd.Timestamp(date)))

    def slice(self, period):
        a, b = PERIODS[period]
        return slice(self.idx(a), self.idx(b) + 1)

    def window_starts(self, warm, rho, train_mask=None):
        """Month-start day indices t0 such that the warm-up [t0-warm, t0) and the target window [t0, t0+rho)
        both lie inside the training period.  With ``train_mask`` (bool per day, cross-validation) the
        target window must lie on training days only; the warm-up only needs forcing (t0 - warm >= 0)."""
        if train_mask is not None:
            return np.array([t for t in self.month_first if t - warm >= 0 and t + rho <= self.nt
                             and train_mask[t:t + rho].all()])
        tr = self.slice("train")
        return np.array([t for t in self.month_first if t - warm >= tr.start and t + rho <= tr.stop])

    def cv_block(self, k):
        a, b = CV_BLOCKS[k]
        return slice(self.idx(a), self.idx(b) + 1)

    def cv_train_mask(self, k):
        m = np.zeros(self.nt, bool)
        for j in range(len(CV_BLOCKS)):
            if j != k:
                m[self.cv_block(j)] = True
        return m

    def complete_months(self, t0, t1):
        """Month indices fully contained in [t0, t1) and their (start, stop) day offsets relative to t0."""
        ms = []
        for m in np.unique(self.day_month[t0:t1]):
            a = self.month_first[m]
            b = a + self.month_ndays[m]
            if a >= t0 and b <= t1:
                ms.append((int(m), a - t0, b - t0))
        return ms

    # ------------------------------------------------------------------ tensors
    def batch(self, basins, starts, length, device="cpu"):
        """Daily forcing/static tensors for ``basins`` (index array) over [start, start+length) per sample."""
        basins = np.asarray(basins)
        starts = np.broadcast_to(np.asarray(starts), basins.shape)
        take = lambda a: np.stack([a[b, s:s + length] for b, s in zip(basins, starts)])
        P = take(self.arr["prcp"])
        T = take(self.arr["tmean"])
        PET = take(self.arr["pet_harg"])
        out = dict(
            P=P, T=T, PET=PET, RN=take(self.arr["rn"]), LAI=take(self.lai), LAIn=take(self.lai_n),
            sin=np.stack([self.arr["sin_doy"][s:s + length] for s in starts]),
            cos=np.stack([self.arr["cos_doy"][s:s + length] for s in starts]),
            Q=take(self.arr["q_obs"]),
            attrs=self.arr["attrs_norm"][basins], lai_mean=self.arr["lai_mean"][basins],
            slope_z=self.arr["slope_z"][basins], frac_snow=self.arr["frac_snow"][basins],
        )
        mu, sd = self.v1_norm
        out["Zn"] = (np.stack([P, T, PET], -1) - mu) / sd
        out = {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=device) for k, v in out.items()}
        out["basins"], out["starts"] = basins, np.asarray(starts)
        return out

    def full(self, device="cpu", basins=None, start=0, stop=None):
        basins = np.arange(self.nb) if basins is None else np.asarray(basins)
        stop = self.nt if stop is None else stop
        return self.batch(basins, np.full(len(basins), start), stop - start, device)
