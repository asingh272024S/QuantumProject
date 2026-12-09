# Quantum Option Pricing with QAE

My CS4134 bonus project. I price a European call option using Quantum Amplitude Estimation in Qiskit and compare it to Black-Scholes and Monte Carlo. Everything runs on Qiskit's noiseless simulator.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running it

```
python checks.py
python run_noiseless.py
python make_figures.py
```

`checks.py` tests each part of the circuit, `run_noiseless.py` runs the simulation and saves a table, and `make_figures.py` makes the plots. Everything gets saved in the `results` folder.
