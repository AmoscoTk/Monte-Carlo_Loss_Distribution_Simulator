# Monte Carlo Loss Distribution Simulator

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FRM](https://img.shields.io/badge/GARP-FRM%20Part%20I-orange.svg)](https://www.garp.org/frm)
[![Tests](https://img.shields.io/badge/Tests-25%20passing-brightgreen.svg)](#running-tests)

A production-structured implementation of the **Monte Carlo compound loss distribution model** for operational risk capital estimation, implementing the Loss Distribution Approach (LDA) as prescribed under the Basel II/III Advanced Measurement Approach (AMA).

Aligned with the **GARP FRM Part I curriculum** (Book 4: Valuation and Risk Models, Chapter 7).

---

## Mathematical Framework

Aggregate annual operational loss is modelled as a compound random variable:

$$L = \sum_{i=1}^{N} X_i$$

where the two stochastic components are independent:

| Component | Distribution | Rationale |
|-----------|-------------|-----------|
| **N** — Loss frequency | Poisson(λ) | Independent events at constant rate; single parameter (mean = variance = λ) |
| **X_i** — Loss severity | LogNormal(μ, σ²) | Strictly positive; right-skewed; tractable parameter estimation |

### Lognormal Parameter Derivation

Given observable statistics (mean *m*, standard deviation *s*) of individual loss size:

$$w = \left(\frac{s}{m}\right)^2, \qquad \mu = \ln\!\left(\frac{m}{\sqrt{1+w}}\right), \qquad \sigma^2 = \ln(1+w)$$

Each severity draw: sample $Z \sim \mathcal{N}(\mu, \sigma^2)$, then $X_i = e^Z$.

### Risk Measures

$$\text{EL} = \lambda \cdot m \qquad \text{(analytical)}$$

$$\text{VaR}_\alpha = F_L^{-1}(\alpha) \qquad \text{(α-th percentile of simulated distribution)}$$

$$\text{ES}_\alpha = \mathbb{E}[L \mid L > \text{VaR}_\alpha] \qquad \text{(average tail loss)}$$

$$\text{Capital} = \text{VaR}_\alpha - \text{EL} \qquad \text{(unexpected loss, Basel AMA convention)}$$

### GARP Curriculum Validation

The GARP textbook worked example (Book 4, Ch.7): λ=4, mean=80, std=40 produces μ=4.2705, σ=0.4724 and EL=320. This implementation reproduces all three values to machine precision.

---

## Project Structure

```
Monte-Carlo_Loss_Distribution_Simulator/
│
├── src/
│   ├── __init__.py          # Public API
│   ├── simulator.py         # Core simulation engine + lognormal conversion
│   ├── reporting.py         # Console reports + 5-panel dashboard
│   └── sensitivity.py       # Parameter sensitivity sweep
│
├── tests/
│   └── test_simulator.py    # 25 unit and integration tests
│
├── outputs/                 # Generated charts (git-ignored; produced by main.py)
│   └── .gitkeep
│
├── main.py                  # End-to-end runner
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone https://github.com/AmoscoTk/Monte-Carlo_Loss_Distribution_Simulator.git
cd Monte-Carlo_Loss_Distribution_Simulator

python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

---

## Quick Start

```bash
python main.py
```

This runs two examples (GARP curriculum + practical banking scenario), a sensitivity analysis, and saves three dashboard charts to `outputs/`.

---

## Usage as a Library

### Run a simulation

```python
from src import run_simulation, print_report, plot_dashboard

result = run_simulation(
    lam           = 6,            # avg loss events per year
    mean_severity = 1_500_000,    # average individual loss (USD)
    std_severity  = 800_000,      # std deviation of individual loss (USD)
    n_trials      = 100_000,      # simulation iterations
    seed          = 42,           # reproducibility
)

print_report(result)
plot_dashboard(result, save_path="outputs/my_simulation.png")
```

### Step-by-step pedagogical trace

```python
from src import walkthrough

walkthrough(lam=4, mean_severity=80, std_severity=40)
```

Sample output:
```
══════════════════════════════════════════════════════════════════
  STEP-BY-STEP WALKTHROUGH
══════════════════════════════════════════════════════════════════
  λ = 4  |  mean severity = 80  |  std = 40
  Lognormal params → μ = 4.2705,  σ = 0.4724

  Trial 1:
    Step 1 │ Frequency sample  : n = 5 loss events
    Step 2 │ Severity samples (5 draws):
           │   Loss 1: exp(4.1023) =        60.48
           │   Loss 2: exp(4.8765) =       131.22
           │   ...
    Step 3 │ Aggregate loss     :      527.41
```

### Sensitivity analysis

```python
from src import run_sensitivity, plot_sensitivity

sens = run_sensitivity(base_lam=6, base_mean=1_500_000, base_std=800_000)
plot_sensitivity(base_lam=6, base_mean=1_500_000, sensitivity=sens,
                 save_path="outputs/sensitivity.png")
```

---

## Sample Console Output

```
══════════════════════════════════════════════════════════
   MONTE CARLO LOSS DISTRIBUTION — RESULTS REPORT
══════════════════════════════════════════════════════════

INPUTS
  Average Loss Frequency (λ)   :            4
  Severity Mean                :        80.00
  Severity Std Dev             :        40.00
  Lognormal μ                  :       4.2705
  Lognormal σ                  :       0.4724
  Simulation Trials            :      100,000

EXPECTED LOSS
  Simulated EL                 :       320.36
  Analytical EL  (λ × mean)    :       320.00    ← confirms convergence
  Convergence error            :        0.113%

VALUE AT RISK
  VaR  95.0%                   :       646.50
  VaR  99.0%                   :       822.48
  VaR  99.9%                   :     1,047.43

EXPECTED SHORTFALL
  ES   95.0%                   :       755.50
  ES   99.0%                   :       921.59
  ES   99.9%                   :     1,134.15

REQUIRED CAPITAL  (VaR − EL)
  Capital at 99.0%             :       502.12
  Capital at 99.9%             :       727.06
```

---

## Running Tests

```bash
pip install pytest pytest-cov
pytest tests/ -v
pytest tests/ -v --cov=src --cov-report=term-missing
```

The suite contains 25 tests across four categories:

| Category | Tests | What is validated |
|----------|-------|------------------|
| Lognormal parameter conversion | 10 | Round-trip accuracy, GARP values, error handling |
| Single-year simulation | 4 | Correctness of frequency × severity × aggregation |
| Full simulation statistics | 9 | EL convergence, VaR monotonicity, ES > VaR, reproducibility |
| Edge cases | 3 | Very rare events, high CV, large λ |

---

## FRM Exam Relevance

| FRM Curriculum Topic | Implementation |
|---------------------|----------------|
| Poisson frequency distribution | `simulator.py` — `simulate_one_year()` |
| Lognormal severity distribution | `simulator.py` — `lognormal_params()` |
| GARP parameter formula (μ, σ from m, s) | `lognormal_params()` with exact Book 4 derivation |
| Monte Carlo 4-step procedure | `run_simulation()` |
| Expected Loss (EL = λ × m) | `SimulationResult.el_analytical` |
| Value at Risk and Expected Shortfall | `SimulationResult.var_*/es_*` |
| Required Capital = VaR − EL | `SimulationResult.capital_*` |
| Advanced Measurement Approach (AMA) | Full LDA implementation |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical computation, random sampling |
| `scipy` | Statistical distributions |
| `matplotlib` | Visualisation dashboard |

---

## License

Distributed under the **MIT License**. See `LICENSE`.

---

## References

1. GARP. *Financial Risk Manager Exam Part I: Valuation and Risk Models*, Chapter 7. Pearson, 2023.
2. Hull, J. *Risk Management and Financial Institutions*, 5th ed. Wiley, 2018.
3. Basel Committee on Banking Supervision. *Operational Risk — Supervisory Guidelines for the Advanced Measurement Approaches*. BIS, 2011.
4. McNeil, A., Frey, R., Embrechts, P. *Quantitative Risk Management*. Princeton University Press, 2015.
