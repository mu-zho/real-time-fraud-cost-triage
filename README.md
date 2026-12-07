# Real-Time Fraud Cost Triage Engine

[![CI](https://github.com/mu-zho/real-time-fraud-cost-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/real-time-fraud-cost-triage/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Real-time payment fraud scoring, strictly causal entity/graph velocity engineering, and amount-aware 3-zone expected-cost triage built on all 590,540 Vesta transactions in IEEE-CIS Fraud Detection. Replaces static probability cutoffs with a Lagrangian-constrained 3-zone policy (`Auto-Approve`, `Step-Up Review`, `Auto-Decline`) and 14-day delayed-label drift recalibration under a verified sub-50ms SLA (`18.05 ms` p95). All metrics below come directly from [`reports/metrics_summary.json`](reports/metrics_summary.json) and match [`docs/Real_Time_Fraud_Cost_Triage_Case_Study.pdf`](docs/Real_Time_Fraud_Cost_Triage_Case_Study.pdf).

**Live Demo:** [Open Interactive Fraud Triage Simulator](https://real-time-fraud-cost-triage.streamlit.app/) | [View 9-Slide Case Study PDF](docs/Real_Time_Fraud_Cost_Triage_Case_Study.pdf)

---

## Business Impact & Executive Summary

Flat probability cutoffs ignore transaction dollar exposure: declining a `$25` purchase at `15%` risk costs more in margin churn than expected chargeback loss, whereas approving a `$1,500` purchase at `6%` risk exposes `$91+` in expected chargebacks. Across `172,981` unseen Month 5-6 Holdout transactions (`$1,046,341` Approve-All chargeback baseline with `$20` dispute fees), **Amount-Aware 3-Zone Triage** (`Value-Weighted LightGBM + Isotonic`, Validation shadow price `lam* = $14.67`) delivers **$416,022** in net savings (**39.8%** cost reduction, **51.4%** fraud dollar capture, **98.15%** legitimate approval rate) while keeping manual review at **1.85%** under the `2.0%` operations ceiling, doubling the `$208,141` savings of a static `p >= 0.50` cutoff:

| Policy (Month 5-6 Holdout) | Approve % | Review % | Decline % | Fraud $ Capture | False-Decline Rate | Net Savings ($) |
|---|---:|---:|---:|---:|---:|---:|
| **Approve All (No Defense)** | `100.00%` | `0.00%` | `0.00%` | `0.0%` | `0.000%` | `$0` |
| **Heuristic Velocity Rules** | `82.35%` | `0.00%` | `17.65%` | `31.3%` | `16.628%` | `-$733,019` |
| **Fixed Cutoff (`p >= 0.50`)** | `98.41%` | `0.00%` | `1.59%` | `20.2%` | `0.438%` | `$208,141` |
| **Fixed F1-Optimal Cutoff** | `97.17%` | `0.00%` | `2.83%` | `28.3%` | `1.416%` | `$236,719` |
| **Fixed Top-K Block** | `94.75%` | `0.00%` | `5.25%` | `41.9%` | `3.565%` | `$242,642` |
| **Amount-Aware 3-Zone Triage** | **`95.12%`** | **`1.85%`** | **`3.03%`** | **`51.4%`** | **`1.852%`** | **`$416,022` (`39.8%` cut)** |

> **Why dollar-aware calibration matters:** Across the 5 benchmarked models, `Value-Weighted LightGBM` (`Isotonic`) achieves the highest Month 4 Validation savings (`$366,278`), Holdout `ROC-AUC 0.8843`, and `PR-AUC 0.4574` ahead of `Unweighted LightGBM` (`$361,629` Val, `PR-AUC 0.4570`), `Focal-Loss LightGBM` (`$338,248` Val, `PR-AUC 0.4384`), `L2 Logistic Regression` (`$276,976` Val, `PR-AUC 0.2645`), and `Heuristic Velocity Rules` (`$41,770` Val, `PR-AUC 0.0743`). Isotonic calibration on Month 4 cuts Holdout `ECE` from `0.00727` to `0.00597` and Dollar-Weighted Calibration Error (`DWCE`) from `0.00841` to `0.00675`.

<p>
  <img src="reports/figures/triage_policy_savings.png" width="49%" alt="Holdout Net Economic Savings Across Fraud Triage Policies" />
  <img src="reports/figures/dynamic_triage_frontier.png" width="49%" alt="Amount-Aware 3-Zone Dynamic Decision Boundaries" />
</p>

### Unit Economics Sensitivity & Noise Stress Analysis (Holdout `172,981` Txns)

Evaluated across three cost/capacity regimes (`lam*` fitted strictly on Month 4 Validation), plus a 5-draw Monte Carlo logit score-noise test (`N(0, 0.25)`) on intact Holdout ground truth:

| Scenario | CB Fee / FD Margin / Ops Cost / Cap | Shadow `lam*` | 3-Zone Savings ($) | Fixed `p >= 0.50` ($) | Cost Reduction | Fraud $ Capture |
|---|---|---:|---:|---:|---:|---:|
| **Conservative (High-Friction)** | `$15 / 30.0% / $5.00 / 1.5%` | `$10.29` | `$292,152` | `$186,732` | `28.74%` | `40.6%` |
| **Base Case (Config Default)** | `$20 / 20.0% / $3.50 / 2.0%` | **`$14.67`** | **`$416,022`** | **`$208,141`** | **`39.76%`** | **`51.4%`** |
| **High-Attack (Stress)** | `$35 / 15.0% / $3.00 / 3.0%` | `$13.84` | `$620,051` | `$271,670` | `48.65%` | `61.2%` |

- **Score-Noise Stress Test:** Under `N(0, 0.25)` logit noise across 5 Monte Carlo draws, 3-Zone Triage retains **97.06%** of Base Case savings (`$403,789` mean, `$396,962` minimum).

---

## System Architecture

```mermaid
flowchart LR
    A["IEEE-CIS Vesta (590,540 txns + 144,233 identity)"] --> B["DuckDB Out-of-Core Join & Pandera Audit"]
    B --> C["4-Period Chronological Split (M1-3 / M4 / M5 / M6)"]
    C --> D["153 Strict As-Of Velocity, Graph & Curated V-Features"]
    D --> E["5-Model Benchmark & Value-Weighted Calibration (MLflow)"]
    E --> F["Lagrangian 3-Zone Cost Triage & 14-Day Delayed Recalibration"]
    B --> G["Evidently Drift (40k Strata) & Rail Parity Governance"]
    F --> H["Sub-50ms FastAPI Service & 4-Tab Streamlit Simulator"]
```

A central configuration ([`configs/config.yaml`](configs/config.yaml)) and single-source metrics store ([`reports/metrics_summary.json`](reports/metrics_summary.json)) drive DuckDB ingestion, MLflow experiment tracking, FastAPI serving (`/health`, `/model-info`, `/score-transaction`, `/triage-policy`), and the 4-tab Streamlit simulator backed by an exact compact Holdout array (`3.16 MB` total cloud bundle, `0.00%` Base Case simulation error).

---

## Key Engineering Decisions

### 1. Full 590,540-Row DuckDB Audit & Chronological Splits

DuckDB streams `train_transaction.csv` (`683.35 MB`) and `train_identity.csv` (`26.53 MB`) into a `57.81 MB` ZSTD Parquet ([`src/data/ingest.py`](src/data/ingest.py), [`src/data/validate.py`](src/data/validate.py)) with `0` duplicate IDs, `0` join fan-out violations, `144,233` identity matches (`24.42%`), `$79.74M` GMV, and `$3,083,845` fraud exposure (`3.50%`). Transactions split strictly by `TransactionDT` into Train Month 1-3 (`319,934`), Val Month 4 (`97,625`), Early Holdout Month 5 (`83,655`), and Late Holdout Month 6 (`89,326`).

### 2. Zero-Leakage As-Of Entity/Graph Velocity & TreeSHAP Drivers

Rather than full-dataset UID aggregations that leak future chargebacks, `compute_asof_entity_features` ([`src/features/build_dataset.py`](src/features/build_dataset.py), [`tests/test_anti_leakage.py`](tests/test_anti_leakage.py)) streams rows chronologically and flushes entity state only when `TransactionDT` strictly advances (`25` as-of velocity & 7-day graph fan-in features across `card1+addr1`, `uid_proxy`, `P_emaildomain`, and `DeviceInfo`, accounting for `13.89%` of total Holdout TreeSHAP attribution alongside `76.33%` payment/identity and `9.78%` Train-curated `V`-features across `153` total features).

<p>
  <img src="reports/figures/shap_fraud_drivers.png" width="49%" alt="Top 12 TreeSHAP Fraud Drivers Across 10k Holdout Sample" />
  <img src="reports/figures/shap_velocity_drivers.png" width="49%" alt="Top 10 Strictly As-Of Entity Velocity and 7-Day Graph SHAP Drivers" />
</p>

### 3. Value-Weighted Calibration, 3-Zone Economics & 14-Day Delayed Recalibration

Solving the Lagrangian dual on Month 4 Validation (`lam* = $14.67`) yields ticket-aware thresholds ([`src/models/cost_triage.py`](src/models/cost_triage.py), [`src/models/train_fraud.py`](src/models/train_fraud.py)) where small tickets (`< $125`) bypass costly `$3.50` manual review and `$1,500` tickets trigger Step-Up Review at `4.78%` risk. In Month 6 (`89,326` txns), weekly Platt recalibration restricted to 14-day mature labels cuts calibration error by **51.9%** (`ECE 0.00787 -> 0.00379`) and reduces false declines by `25.7 bps` (`-$12,030` friction), gaining `+$3,532` in Days 158-171 while quantifying the `-$1,226` net cost of the 14-day lag blind spot during the late-month `4.18%` fraud spike.

<p>
  <img src="reports/figures/model_pr_and_calibration.png" width="100%" alt="Out-of-Time Holdout Precision-Recall and Calibration Curves" />
</p>
<p>
  <img src="reports/figures/concept_drift_recalibration.png" width="100%" alt="6-Month Fraud Rate Shift and Month-6 14-Day Delayed Recalibration" />
</p>

### 4. Evidently Drift Governance, Payment Rail Parity & Sub-50ms SLA

Evidently monitoring across balanced `40,000`-row strata ([`src/monitoring/drift_audit.py`](src/monitoring/drift_audit.py), [`src/api/main.py`](src/api/main.py)) detects `2/14` drifted features (`D2`, `id_31_freq`) between Train and Month 5/6. Segment parity auditing surfaces `ProductCD` false-decline differences (`0.71%` on `W` vs `9.73%` on `H`, driven by `1.95%` vs `6.26%` base fraud rates). Native LightGBM `pred_contrib=True` computes single-transaction probability, 5 local TreeSHAP drivers, and 3-zone triage in **18.05 ms p95** (`17.66 ms` p50, well under `50 ms`), keeping the serialized bundle at `1.39 MB`.

<p>
  <img src="reports/figures/segment_parity_and_latency.png" width="100%" alt="ProductCD Parity Audit and FastAPI Sub-50ms Latency SLA" />
</p>

---

## Project Structure

```text
real-time-fraud-cost-triage/
├── .github/workflows/ci.yml                # Ruff + Pytest CI pipeline
├── .streamlit/config.toml                  # GitHub Light & Dark dual theme
├── app/
│   ├── data/                               # Precomputed cloud bundle (3.16 MB total, 1.39 MB model)
│   └── dashboard.py                        # 4-tab Streamlit 1.57+ interactive simulator & scorer
├── configs/config.yaml                     # Chronological splits, features, & 3-zone economics
├── docs/
│   └── Real_Time_Fraud_Cost_Triage_Case_Study.pdf  # 9-slide CanonicalDeck executive report
├── reports/
│   ├── figures/                            # 7 static analytical charts (>= 240 DPI)
│   ├── data_quality_audit.json             # 590,540-row Pandera & DuckDB reconciliation audit
│   └── metrics_summary.json                # Single source of truth for all metrics
├── src/
│   ├── api/main.py                         # FastAPI real-time scoring, TreeSHAP & policy service
│   ├── data/{ingest.py,validate.py}        # Out-of-core HF/Kaggle ingestion & Pandera audit
│   ├── features/build_dataset.py           # Strictly causal as-of entity/graph velocity pipeline
│   ├── models/{calibrators.py,cost_triage.py,train_fraud.py}  # Lagrangian 3-zone optimizer, 5-model suite & recalibration
│   ├── monitoring/drift_audit.py           # Evidently temporal drift & payment rail parity audit
│   ├── reporting/build_figures.py          # Matplotlib figure builder
│   └── utils/config.py                     # YAML config & atomic JSON utilities
├── tests/                                  # 31 automated tests (contracts, anti-leakage, math, API, UI)
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── requirements.txt                        # Lean Streamlit Community Cloud runtime
```

---

## Quickstart

Prerequisites: Python 3.12, `uv`, and Docker (optional).

```bash
# 1. Install dependencies and verify all 31 automated checks + lint
uv sync --all-groups
uv run ruff check .
uv run pytest -v

# 2. Launch FastAPI scoring service (http://localhost:8000/docs) and Streamlit UI
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
uv run streamlit run app/dashboard.py

# 3. Or run via Docker Compose
docker compose up --build

# 4. Reproduce the full 590,540-row IEEE-CIS pipeline locally
make ingest && make validate && make features && make train && make drift && make figures
```

---

## License & Author

- Source code licensed under the [MIT License](LICENSE); underlying [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) payment data (Vesta Corporation, ingested via the public mirror [`aliceczr/ieee-fraud-detection`](https://huggingface.co/datasets/aliceczr/ieee-fraud-detection)) remains subject to Kaggle competition terms.
- Author: **Rifqi Sirojul Muzhoffar (mu-zho)** ([github.com/mu-zho](https://github.com/mu-zho))
