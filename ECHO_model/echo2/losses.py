"""Loss terms.

* Discharge: EcoHydroGrad v1 ``RmseLossComb`` (alpha = 0.25), unchanged in every experiment.
* ET (Exp. D): monthly FLUXCOM X-BASE ET.  Per-sample mean removed from model and
  observation before comparison (normalised squared error of anomalies), so the
  term constrains seasonality and month-to-month variability but not the
  long-term mean.  Reason: in WY2002-2014 FLUXCOM ET is on median 89 mm/yr lower
  than P - Q from Daymet/USGS; a closed model cannot honour both means.
* TWSA (Exp. D): GRACE JPL mascon anomalies; again per-sample demeaned.  Each
  basin is weighted by 1/(number of selected basins sharing its dominant mascon),
  so a mascon counts once rather than once per basin inside it.
"""

from __future__ import annotations

import numpy as np
import torch

from echo_model.losses import RmseLossComb


def q_loss(sim, obs, alpha=0.25):
    """RmseLossComb on [B, T] tensors (v1 expects [T, B, 1])."""
    return RmseLossComb(alpha=alpha)(sim.t().unsqueeze(-1), obs.t().unsqueeze(-1))


def monthly_means(x, data, starts, warm):
    """Monthly means of daily model output x [B, Tm] over complete months.  Returns list per sample of
    (month indices array, tensor of means)."""
    res = []
    for i, s in enumerate(starts):
        t0 = int(s) + warm
        ms = data.complete_months(t0, t0 + x.shape[1])
        if not ms:
            res.append((np.array([], int), x.new_zeros(0)))
            continue
        vals = torch.stack([x[i, a:b].mean() for _, a, b in ms])
        res.append((np.array([m for m, _, _ in ms]), vals))
    return res


def anomaly_nse_loss(sim_monthly, obs_table, basins, weights=None, min_months=6):
    """sum_i w_i * sum_m (s'_im - o'_im)^2 / sum_m o'_im^2 / sum_i w_i  with ' = mean removed over common months."""
    num, den = [], []
    for i, (months, s) in enumerate(sim_monthly):
        if len(months) == 0:
            continue
        o = torch.as_tensor(obs_table[basins[i], months], dtype=s.dtype, device=s.device)
        ok = torch.isfinite(o)
        if int(ok.sum()) < min_months:
            continue
        so, oo = s[ok], o[ok]
        so, oo = so - so.mean(), oo - oo.mean()
        w = 1.0 if weights is None else float(weights[basins[i]])
        num.append(w * ((so - oo) ** 2).sum() / torch.clamp((oo ** 2).sum(), min=1e-6))
        den.append(w)
    if not num:
        return None
    return torch.stack(num).sum() / sum(den)
