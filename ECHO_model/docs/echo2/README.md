# EcoHydroGrad v2 (Blougouras-consistent physics) – documentation index

> **Naming.** The public model name is **EcoHydroGrad** (formerly ECHO). The `ECHO_model/` directory, the `echo2` Python package and archived run files keep their old names for backward compatibility.

Branch `echo2-blougouras-physics`; baseline tagged `echo-v1-baseline` (unchanged code in `echo_model/`).

**Recommended configuration: `configs/experiments/B2.yaml`** (B with θαk log-uniform on [0.01, 10]). It was adopted in stage 2 after blocked cross-validation; see RESULTS.md §11.

| Document | Content |
|---|---|
| [AUDIT.md](AUDIT.md) | Equation-by-equation comparison of EcoHydroGrad v1 with Blougouras et al. (2026), dead parameters (gradient audit), loader defects, groundwater bounds, notes on the reference code |
| [EQUATIONS.md](EQUATIONS.md) | Every EcoHydroGrad v2 equation, parameter ranges, changes from v1, approximations |
| [DATA.md](DATA.md) | Basin selection, data sources and processing, missing or deficient data |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Experiment definitions, common protocol, reproducibility; §4: stage-2 decision rules (written before the runs) and outcomes |
| [MODEL_B2_README.md](MODEL_B2_README.md) | B2 for presentations: equations, inputs, outputs, training, corrected equations v1 → v2, figure list |
| [RESULTS.md](RESULTS.md) | 32-basin results, interpretation, negative results, recommendation; §11: stage 2 (B → B2); §12: B2 on all 671 basins |

Code: `echo2/`
* `physics.py`: daily step
* `model.py`: parameter network, routing, spin-up
* `baseline_v1.py`: Exp. A adapter
* `data_build.py`, `data_qa.py`, `netrad.py`, `select_basins.py`, `data.py`
* `train.py` (with `--cv-fold`), `losses.py`, `evaluate.py`, `cv_eval.py`, `stats.py`, `figures.py`, `sensitivity.py`
* `tests_physics.py`, `gradient_audit.py`

Reproduce (from `ECHO_model/`):

```bash
python -m echo2.select_basins          # basin_sets/ (already committed)
python -m echo2.data_build && python -m echo2.data_qa   # data_cache/ (already committed; needs local raw data)
python -m echo2.tests_physics && python -m echo2.gradient_audit
bash scripts/run_echo2_32basins.sh     # 21 runs, plus D_et, D_tws, B_drift_strong (seed 1) via echo2.train
# stage 2 (fixing B): round 1, blocked CV of B and of B_ak (= B2)
bash scripts/run_echo2_stage2.sh round1 && bash scripts/run_echo2_stage2.sh cvB && bash scripts/run_echo2_stage2.sh cvBak
python -m echo2.evaluate && python -m echo2.stats && python -m echo2.cv_eval
python -m echo2.sensitivity B_s1 C_s1 D_s1 B_ak_s1 && python -m echo2.figures
# B2 on all 671 basins (data_cache/camels671 built with data_build; ~2 h for 3 seeds on CPU)
bash scripts/run_echo2_671.sh
python -m echo2.evaluate --runs results/echo2/runs671 --out results/echo2/eval671 --cache data_cache/camels671
python -m echo2.figures671
```
