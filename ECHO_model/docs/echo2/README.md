# ECHO v2 (Blougouras-consistent physics) – documentation index

Branch `echo2-blougouras-physics`; baseline tagged `echo-v1-baseline` (unchanged code in `echo_model/`).

| Document | Content |
|---|---|
| [AUDIT.md](AUDIT.md) | Equation-by-equation comparison of ECHO v1 with Blougouras et al. (2026), dead parameters (gradient audit), loader defects, groundwater bounds, notes on the reference code |
| [EQUATIONS.md](EQUATIONS.md) | Every ECHO v2 equation, parameter ranges, changes from v1, approximations |
| [DATA.md](DATA.md) | Basin selection, data sources and processing, missing or deficient data |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Experiment definitions, common protocol, reproducibility |
| [RESULTS.md](RESULTS.md) | 32-basin results, interpretation, negative results, recommendation |

Code: `echo2/`
* `physics.py`: daily step
* `model.py`: parameter network, routing, spin-up
* `baseline_v1.py`: Exp. A adapter
* `data_build.py`, `data_qa.py`, `netrad.py`, `select_basins.py`, `data.py`
* `train.py`, `losses.py`, `evaluate.py`, `stats.py`, `figures.py`, `sensitivity.py`
* `tests_physics.py`, `gradient_audit.py`

Reproduce (from `ECHO_model/`):

```bash
python -m echo2.select_basins          # basin_sets/ (already committed)
python -m echo2.data_build && python -m echo2.data_qa   # data_cache/ (already committed; needs local raw data)
python -m echo2.tests_physics && python -m echo2.gradient_audit
bash scripts/run_echo2_32basins.sh     # 21 runs, plus D_et, D_tws, B_drift_strong (seed 1) via echo2.train
python -m echo2.evaluate && python -m echo2.stats && python -m echo2.sensitivity B_s1 C_s1 D_s1 && python -m echo2.figures
```
