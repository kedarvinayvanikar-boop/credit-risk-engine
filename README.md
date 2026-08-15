# Credit Risk Transition & Expected Loss Engine

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/SQLite-Database-003B57?style=flat&logo=sqlite&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-Matrix%20Math-013243?style=flat&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/pandas-Data%20Pipeline-150458?style=flat&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/Status-Complete-22c55e?style=flat"/>
</p>

<p align="center">
  <b>A from-scratch credit risk engine built in Python and SQL.</b><br/>
  Simulates 1,000 borrowers over 24 months · Estimates a Markov transition matrix ·
  Projects 12-month PD via matrix exponentiation · Computes EL = PD × LGD × EAD ·
  Runs a recession stress test · Delivers an interactive browser dashboard.
</p>

---

## Final Report

![Credit Risk Final Report](outputs/final_report.png)

> *Left to right: baseline vs stressed transition matrices · 12-month PD by state · EL by state and segment · top-15 borrower risk concentration · full PD distribution.*

---

## What This Project Does

| Step | Script | What it builds |
|------|--------|---------------|
| 1 | `01_generate_portfolio.py` | 1,000 synthetic borrowers × 24 months = 24,000 rows |
| 2 | `02_engineer_features.py` | Utilization ratio, DTI, delinquency flags |
| 3 | `03_assign_states.py` | Piecewise rule: A / B / C / D / Default |
| 4 | `04_build_transitions.py` | 23,000 consecutive (from → to) state pairs |
| 5 | `05_estimate_matrix.py` | 5×5 row-stochastic transition matrix |
| 6 | `06_project_pd.py` | 12-month PD via P¹² and matrix lookup |
| 7 | `07_compute_expected_loss.py` | EL = PD × LGD × EAD, borrower + portfolio level |
| 8 | `08_stress_and_report.py` | Recession stress + 6-panel visual report |
| 9 | `09_dashboard.py` | Interactive browser dashboard (Chart.js) |

---

## Key Results

<table>
<tr>
<td align="center"><b>1,000</b><br/><sub>Borrowers simulated</sub></td>
<td align="center"><b>24,000</b><br/><sub>Borrower-month rows</sub></td>
<td align="center"><b>$4.06M</b><br/><sub>Total portfolio EAD</sub></td>
<td align="center"><b>$542K</b><br/><sub>Baseline expected loss</sub></td>
<td align="center"><b>+22.6%</b><br/><sub>Stressed EL uplift</sub></td>
</tr>
</table>

### 12-month PD by starting state

| State | Description | Baseline PD | Stressed PD |
|-------|-------------|-------------|-------------|
| **A** | Current — 0 DPD | 0.34% | 1.17% |
| **B** | Early delinquency — 1–29 DPD | 4.05% | 9.77% |
| **C** | Moderate delinquency — 30–59 DPD | 18.59% | 32.53% |
| **D** | Severe delinquency — 60–89 DPD | 36.21% | 50.30% |
| **Default** | Charged-off — 90+ DPD | 100% | 100% |

### Transition matrix (one-month empirical probabilities)

|  | →A | →B | →C | →D | →Default |
|--|----|----|----|----|----------|
| **A** | 0.969 | 0.031 | 0.000 | 0.000 | 0.000 |
| **B** | 0.029 | 0.911 | 0.059 | 0.001 | 0.000 |
| **C** | 0.000 | 0.068 | 0.775 | 0.157 | 0.000 |
| **D** | 0.000 | 0.001 | 0.065 | 0.886 | 0.048 |
| **Default** | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/kedarvinayvanikar-boop/credit-risk-engine.git
cd credit-risk-engine

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline (opens dashboard in browser at the end)
python run_all.py
```

Or run scripts individually in order from the `src/` folder.

---

## Repository Structure

```
credit-risk-engine/
│
├── run_all.py                        ← run everything in one command
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── src/
│   ├── 01_generate_portfolio.py      ← synthetic data generation
│   ├── 02_engineer_features.py       ← utilization, DTI, flags
│   ├── 03_assign_states.py           ← piecewise state classification
│   ├── 04_build_transitions.py       ← LEAD() / shift(-1) transitions
│   ├── 05_estimate_matrix.py         ← empirical transition matrix
│   ├── 06_project_pd.py              ← P¹² matrix power → 12m PD
│   ├── 07_compute_expected_loss.py   ← EL = PD × LGD × EAD
│   ├── 08_stress_and_report.py       ← recession stress + plots
│   └── 09_dashboard.py               ← interactive browser dashboard
│
├── schema/                            ← reference SQL (views mirroring the
│   ├── borrower_features.sql            Python pipeline's logic; not executed
│   ├── borrower_states.sql              at runtime — table creation happens
│   ├── borrower_transitions.sql         inline in 01_generate_portfolio.py)
│   ├── transition_matrix.sql
│   └── expected_loss.sql
│
├── outputs/
│   ├── final_report.png              ← 6-panel summary figure
│   ├── transition_matrix.csv
│   ├── borrower_pd.csv
│   ├── expected_loss.csv
│   ├── stress_summary.csv
│   └── dashboard.html                ← standalone interactive dashboard
│
└── data/
    └── credit_risk.db                ← SQLite database (10 tables)
```

---

## Database Schema

```
borrowers                    ← 1,000 rows — static borrower info
borrower_monthly_metrics     ← 24,000 rows — raw monthly observations
borrower_features            ← engineered ratios and flags
borrower_states              ← rule-based state per borrower-month
borrower_transitions         ← 23,000 consecutive (from → to) pairs
transition_matrix_long       ← matrix in long format
transition_matrix_meta       ← matrix stored as JSON blob
borrower_pd                  ← 12-month PD per borrower
expected_loss                ← EL per borrower
stress_results               ← baseline vs recession comparison
```

---

## Concepts Demonstrated

**Quantitative finance**
- Markov chain credit migration model
- Empirical transition matrix estimation
- Matrix exponentiation for multi-step PD projection
- Basel II / IFRS 9 expected loss framework (EL = PD × LGD × EAD)
- Recession stress testing with row renormalization
- Absorbing state modelling for Default

**Data engineering**
- Panel data schema with composite primary keys and foreign keys
- SQL window functions (`LEAD`, `PARTITION BY`) for transition extraction
- CTEs, views, and indexed queries in SQLite
- Python–SQLite integration with pandas and sqlite3

**Python**
- `numpy.linalg.matrix_power` for P¹² computation
- `pandas groupby + shift(-1)` for transition building
- `matplotlib` 6-panel figure with GridSpec
- `Chart.js` interactive browser dashboard via Python-generated HTML
- Reproducible simulation with fixed random seed (42)

---

## LGD Assignment by Segment

| Segment | Secured | LGD | Reasoning |
|---------|---------|-----|-----------|
| Prime | Yes | 0.25 | Low-risk borrower + collateral |
| Prime | No | 0.35 | Low-risk, no collateral |
| Near-prime | Yes | 0.35 | Moderate risk + collateral |
| Near-prime | No | 0.45 | Moderate risk, unsecured |
| Subprime | Yes | 0.50 | High-risk, collateral worth less |
| Subprime | No | 0.65 | High-risk, nothing to recover |

---

## License

MIT — see [LICENSE](LICENSE).

---

## Author

**Kedar Vanikar**

---

*Version 1 — student portfolio project. Extensions (ML-based transitions, macro overlays, survival models, CECL provisioning) planned for Version 2.*
