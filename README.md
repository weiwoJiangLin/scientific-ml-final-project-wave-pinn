# Physics-Informed Neural Networks for the 1D Wave Equation

## Deliverables
- Report PDF: [final_report.pdf](report/final_report.pdf)
- Presentation video: [YouTube link](https://youtu.be/qrOuW8pQYPg)

## Overview
This repository studies the one-dimensional wave equation with two complementary approaches: a classical finite difference method (FDM) and a pure physics-informed neural network (PINN). The FDM is the numerical baseline, while the PINN is the learned physics-constrained method.

The project rebuild an earlier homework implementation. The original homework script is preserved in `archive/homework9_wave_pinn_complete.py`.

## Problem Setup
Solve

$$
u_{tt} = v^2 u_{xx}, \qquad x \in [0,1], \quad t \in [0,T], \quad v=1,$$

with homogeneous Dirichlet boundary conditions

$$u(0,t)=u(1,t)=0.$$

The main experiments use pure PINNs by default: no data loss, no sparse supervision, and training driven by the PDE, boundary conditions, and initial conditions.

## Methods
- **FDM baseline:** second-order centered finite differences on a uniform grid, with stability controlled by the CFL number.
- **PINN:** a fully connected neural network trained with PDE residual, boundary-condition, initial-displacement, and initial-velocity losses.

## Cases
- **Case 1:** $u(x,0)=\sin(\pi x)$, $u_t(x,0)=0$
- **Case 2:** $u(x,0)=\sin(\pi x)+0.5\sin(3\pi x)$, $u_t(x,0)=0$

## Current Results
| Experiment | FDM vs exact rel. $L^2$ | PINN vs exact rel. $L^2$ | PINN vs FDM rel. $L^2$ |
| --- | ---: | ---: | ---: |
| `case1_single_mode` | 1.381e-05 | 1.081e-02 | 1.081e-02 |
| `case2_multi_mode` | 1.801e-04 | 2.035e-01 | 2.034e-01 |
| `case2_multi_mode_tuned` | 1.801e-04 | 1.596e-01 | 1.595e-01 |

The tuned case 2 configuration improves the PINN relative $L^2$ error against the exact solution from about 2.03e-1 to 1.60e-1.

## Figures
![Comparison slices](results/case2_multi_mode/figures/comparison_slices.png)

## Repository Structure
```text
.
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- archive/
|   `-- homework9_wave_pinn_complete.py
|-- src/
|   |-- __init__.py
|   |-- utils.py
|   |-- fdm_solver.py
|   |-- pinn_model.py
|   |-- train_pinn.py
|   `-- evaluate.py
|-- experiments/
|   |-- common.py
|   |-- case1_single_mode.py
|   |-- case2_multi_mode.py
|   `-- case2_multi_mode_tuned.py
|-- scripts/
|   `-- collect_results.py
|-- results/
|   |-- case1_single_mode/
|   |-- case2_multi_mode/
|   |-- case2_multi_mode_tuned/
|   `-- metrics_table.csv
|-- report/
|   |-- main.tex
|   |-- references.bib
|   `-- metrics_table.tex
`-- slides/
    `-- outline.md
```

## How to Reproduce
```bash
pip install -r requirements.txt
python -m experiments.case1_single_mode
python -m experiments.case2_multi_mode
python -m experiments.case2_multi_mode_tuned
python scripts/collect_results.py
```

## Saved Outputs
Each experiment writes to its own folder under `results/`. Typical outputs are `summary.json`, `report_numbers.txt`, `model/wave_pinn_model.pt`, `arrays/wave_pinn_arrays.npz`, and a `figures/` directory with heatmaps, comparison slices and loss history.

