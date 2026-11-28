# AQUI-GuaRD: Safe Reinforcement Learning and Transport-Diffusion Bounds for Subsurface Contaminant Plume Remediation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%252B-blue.svg)](https://www.python.org/)

Official implementation of the paper: **"AQUI-GuaRD: Safe Reinforcement Learning and Transport-Diffusion Bounds for Subsurface Contaminant Plume Remediation in Heterogeneous Hydrological Systems"**.

## Repository Structure
- `src/`: Core simulation environment, advection-dispersion transport solvers, Control Barrier Certificate (CBC) safety filters, and CMDP policy optimizers.
- `configs/`: YAML configuration files for hydraulic and geologic parameters.
- `tests/`: Unit tests validating safety bounds and Lyapunov stability functions.
- `scripts/`: Monte Carlo execution and benchmarking scripts for 500 stochastic realizations.

In parents/children directories:
aquiguard-remediation/
├── README.md
├── LICENSE
├── requirements.txt
├── configs/
│   └── default_aquifer.yaml
├── src/
│   ├── __init__.py
│   ├── environment.py     # Heterogeneous Darcy flow & ADRE solver
│   ├── transport.py       # Solute migration & sorption kinetics
│   ├── safety_filter.py   # Control Barrier Certificate (CBC) projection
│   └── agent.py           # CMDP policy optimizer & RL trainer
├── tests/
│   └── test_safety_bounds.py
└── scripts/
    └── run_monte_carlo.py # 500-run Monte Carlo execution script

## Installation
```bash
git clone [https://github.com/your-username/aquiguard-remediation.git](https://github.com/---------------------------/aquiguard-remediation.git)
cd aquiguard-remediation
pip install -r requirements.txt
python scripts/run_monte_carlo.py --episodes 500
