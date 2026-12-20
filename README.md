<div align="center">

# EcoHydroGrad · Differentiable Hydrology

**Learning regionalized rainfall–runoff dynamics with an explicit, closed water balance**

[![Research software](https://img.shields.io/badge/status-research%20prototype-176a65)](docs/evaluation.md) [![CAMELS-US](https://img.shields.io/badge/CAMELS--US-671%20basins-194b50)](docs/evaluation.md) [![PyTorch](https://img.shields.io/badge/framework-PyTorch-EE4C2C)](ECHO_model/requirements.txt) [![Licensing](https://img.shields.io/badge/license-mixed%20%2F%20noncommercial-lightgrey)](LICENSE)

**Hemant Poonia** · IIT Gandhinagar

[EcoHydroGrad project website](https://pooniahemant.github.io/ecohydrograd.html) · [Architecture](docs/architecture.md) · [Evaluation](docs/evaluation.md) · [Quick start](#quick-start) · [Citation](CITATION.cff)

</div>

EcoHydroGrad is a differentiable conceptual rainfall–runoff model combining a snow module, SIMHYD-inspired partitioning, active root-zone storage, groundwater recession and learned routing. The scientific objective is to evaluate the trade-off between streamflow prediction skill and physical water-balance closure, rather than optimize discharge scores alone.

![EcoHydroGrad architecture: learned parameters, physical states, runoff routing and differentiable training](figures/architecture.svg)

## Results at a glance

| Metric (median over 671 basins unless stated) | Closed EcoHydroGrad, epoch 100 | Soft-gate reference |
|---|---:|---:|
| NSE | 0.6848 | 0.7199 |
| KGE | 0.6430 | 0.7503 |
| R² | 0.7310 | 0.7499 |
| Process closure residual (mm/day) | 0.000183 | 0.030563 |
| Cumulative relative water-balance error | 0.0056% | 1.2490% |
| Basins exceeding 1% error | 0 / 671 | 393 / 671 |
| Total external loss / precipitation | 0% | 14.29% |

![Benchmark skill and process closure comparison](figures/skill_closure.svg)

The closed formulation sacrifices some streamflow skill in exchange for much smaller reported water-balance residuals. Its low-flow performance remains a major limitation. These are archived experimental results, not a new rerun or a claim of state-of-the-art superiority.

### Spatial evaluation

| Nash–Sutcliffe efficiency | Kling–Gupta efficiency |
|---|---|
| ![NSE across CAMELS-US](figures/streamflow_nse.png) | ![KGE across CAMELS-US](figures/streamflow_kge.png) |

Original maps clip NSE and KGE to 0–1 for display only; the underlying basin metrics retain negative values.

![Water balance closure diagnostics](figures/water_balance.png)

### Independent evaluation

| FLUXCOM ET | GRACE JPL terrestrial water storage anomaly |
|---|---|
| ![ET validation summary](figures/et_validation.png) | ![Regional TWSA time series](figures/twsa_regional.png) |

The archived FLUXCOM and GRACE comparison includes 164 valid basins: median NSE is 0.468 for ET and 0.351 for TWSA. GRACE basin-scale results are exploratory due to its coarse spatial support. The regional TWSA correlation reported in the supplementary analysis is 0.776 (median). See [evaluation notes](docs/evaluation.md) for scope and caveats.

[Storage-capacity interpretation](figures/storage_capacity.png) · [Example hydrograph](figures/example_hydrograph.png) · [Architecture comparison table](results/architecture_comparison.csv)

## Quick start

The public model name is EcoHydroGrad. The existing `ECHO_model/` directory, `echo_model` Python imports and archived experiment filenames are retained for backward compatibility.

Python 3.10+ recommended. Install dependencies and run the existing five-basin demonstration on CPU:

```bash
git clone https://github.com/pooniahemant/diff_hydro.git
cd diff_hydro/ECHO_model
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_train.py --mode demo --cpu --epochs 1 --batch-size 2 --rho 60 --bufftime 30 --max-iter-ep 2
python scripts/run_evaluate.py --mode demo --cpu --bufftime 30 --checkpoint outputs/demo_run/model_Ep1.pt
```

The demo performs a short training run but evaluates the held-out time series; it is not a reproduction of the 100-epoch national benchmark. See the [walkthrough notebook](ECHO_model/notebooks/train_ECHO_model_step_by_step.ipynb). Use `--mode camels --data-root /path/to/Camels` for locally prepared CAMELS data; full input data are not bundled. The default train/test periods are 1980-10-01 to 1995-09-30 and 1995-10-01 to 2010-09-30.

The saved [epoch-100 checkpoint](ECHO_model/results/ep100_benchmark/model_Ep100_state.pt) and [per-basin benchmark metrics](ECHO_model/results/ep100_benchmark/per_basin_metrics_compare.csv) are included. Only load trusted PyTorch checkpoints.

## Repository layout

```text
ECHO_model/     Standalone PyTorch model, data loaders, demo and benchmark
docs/           Architecture, evaluation and reproducibility notes
figures/        Selected research figures and new technical diagrams
results/        Architecture and regional comparison tables
LICENSES/       Original upstream terms and scoped MIT grant
CITATION.cff    Research software citation
```

Older experiments, manuscript exports, duplicated plots and large diagnostics remain on the [pre-cleanup archive branch](https://github.com/pooniahemant/diff_hydro/tree/archive/pre-cleanup-20261205). The curated branch does not alter the model equations or reported numbers. The original export reports prior smoke testing; this repository reorganization has not independently rerun the training.

## Citation and license

Cite this repository as research software, not as a peer-reviewed publication; see [CITATION.cff](CITATION.cff). The implementation builds on the HydroDL/dPLHBVrelease research lineage. **Mixed licensing:** original documentation and new diagram artwork are MIT; inherited code remains subject to the upstream non-commercial license. [License details](LICENSE) · [Third-party attribution](THIRD_PARTY_NOTICES.md).
