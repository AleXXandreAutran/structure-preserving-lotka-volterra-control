# Lotka–Volterra optimal control

Optimal harvesting for a predator–prey model with diffusion. The code compares IMEX and a positivity-preserving scheme, with two ways of computing the harvest reward.

## Setup

Use Python 3.12. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q code
```

## Run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python code/run_experiments.py
python code/make_figures.py

python code/research_experiments.py
python code/research_figures.py

python code/reduced_global.py
python code/pd_network.py
python code/check_quadrature_theory.py

python code/figure_timing.py
```

The scripts save their results and figures automatically. The timing figure uses the archived measurements in `results/timing/`. Each curve shows the run with median total runtime among five repetitions.

Model parameters and optimization methods are in `code/lotka.py`. A run is accepted when its projected stationarity residual is at most $10^{-6}$.
