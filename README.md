# Themis

**A credit default model that optimizes for dollars, not accuracy — with calibrated probabilities, an honest fairness audit, and a full MLOps wrapper (MLflow, FastAPI, Docker, drift monitoring).**

## The problem

A bank issuing revolving credit makes a binary call on every applicant: approve or reject. Get it wrong in one direction (approve a future defaulter) and the bank eats the loss on the credit line. Get it wrong in the other (reject a good applicant) and the bank forgoes the interest margin it would have earned. Those two mistakes are **not equally expensive** — under the cost model used here, a false negative costs roughly **14x** a false positive — so a model tuned for accuracy or F1 is optimizing the wrong thing entirely. Themis treats this as a cost-minimization problem from the ground up: an asymmetric dollar cost matrix drives the decision threshold, not a 0.5 cutoff or an F1 sweep.

Dataset: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (30,000 accounts, Taiwan, 2005) — chosen over Lending Club for a single reproducible CSV, no API key, and a data-generating process that's already framed as a clean fixed-horizon prediction problem. Full reasoning in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

## Results: baseline vs. main model

| | ROC-AUC | PR-AUC | Brier | Accuracy @0.5 | **Accuracy @cost-optimal** | Cost @0.5 (NT$) | **Cost @cost-optimal (NT$)** | Savings vs naive (NT$) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.755 | 0.527 | 0.139 | 81.6% | 26.6% | 90,656,000 | 40,650,500 | 50,005,500 |
| **XGBoost (main)** | **0.773** | **0.553** | **0.136** | 81.6% | 35.0% | 91,908,500 | **37,905,500** | **54,003,000** |

Cost-optimal threshold for both models: **~0.065** (predicted default probability), against a closed-form optimum of **0.0667** — derived below, not grid-searched blind. On the held-out test set (5,993 accounts) that's roughly **NT$290,000 saved per 1,000 loans** (~US$9,350 at an illustrative 31:1 rate) moving from a naive 0.5 threshold to the cost-optimal one, for the XGBoost model.

**Read the accuracy column carefully — it's supposed to look bad.** At the cost-optimal threshold, accuracy *drops* to 35% because the model is declining almost anyone with more than a ~6.7% predicted default probability. That's correct, not a bug: since a missed defaulter costs ~14x a wrongly-rejected good applicant, the cost-minimizing policy is deliberately conservative. This is the central argument of the project — optimizing the business metric and optimizing accuracy point in opposite directions here.

![Cost curve across thresholds](reports/cost_curve.png)

Full numbers: [`reports/stage2_results_table.csv`](reports/stage2_results_table.csv). Full derivation: [`notebooks/02_model_and_cost_eval.ipynb`](notebooks/02_model_and_cost_eval.ipynb).

## The cost matrix

```
FN (approve a defaulter)        cost = LGD (0.70) x LIMIT_BAL
FP (reject a good applicant)    cost = MARGIN_RATE (0.05) x LIMIT_BAL
TP / TN                          cost = 0
```

`LIMIT_BAL` (credit line) stands in for exposure-at-default. `LGD`/`MARGIN_RATE` are illustrative assumptions (both flagged for swap-in with real portfolio figures), not fit from data — see [`src/cost.py`](src/cost.py). Because both costs scale by the same `LIMIT_BAL`, their ratio — and therefore the cost-minimizing threshold — is constant across every applicant regardless of loan size: `p* = MARGIN_RATE / (MARGIN_RATE + LGD) = 0.0667`. A single global threshold is exact here, not an approximation (Elkan, 2001).

## Explainability

![SHAP global feature importance](reports/shap_summary.png)

`PAY_0` (most recent month's repayment status) dominates by a wide margin, followed by the other recent `PAY_*` months and `LIMIT_BAL` — all in the expected direction, and consistent with the raw correlation ranking found in the EDA stage. Individual waterfall explanations for a high-risk and a low-risk applicant are in [`notebooks/03_explainability_fairness.ipynb`](notebooks/03_explainability_fairness.ipynb).

## Fairness audit

Sensitive attribute: `SEX` (the only unambiguous demographic field in this dataset). Evaluated at the actual deployed decision rule (cost-optimal threshold), not some other arbitrary cutoff.

![Approval rate by sex](reports/fairness_approval_rate.png)

**Honest finding:** male applicants are approved less often (13.9% vs 16.3%) and false-flagged as defaulters more often than female applicants — demographic parity difference ~0.024, equalized odds difference ~0.025. This traces back to a real ~3-point gap in true default rates by sex already visible in the raw data; the model reproduces rather than invents it. That doesn't make it a non-issue: a real deployment would need to weigh this against fair-lending regulation regardless of whether the gap is "explained" by the data.

I also tried the obvious fix — Fairlearn's `ThresholdOptimizer` with an equalized-odds constraint — and it's reported here **because it didn't work**, not despite that: it more than doubled expected cost (NT$38M → NT$88M) without reliably improving the fairness gap, because its default objective (accuracy) has no idea about this project's cost matrix. Bolting on a fairness postprocessor without integrating the business objective can make both cost and fairness worse simultaneously. Full writeup, including why, in the notebook.

## Architecture

```mermaid
flowchart TD
    A["UCI dataset"] -->|src/fetch_data.py| B["data/raw"]
    B -->|"src/data.py: clean, split"| C["train / test"]
    C --> D["src/train.py"]
    D -->|"GridSearchCV + CalibratedClassifierCV"| E["calibrated models"]
    E -->|mlflow.sklearn.log_model| F["MLflow tracking + registry<br/>sqlite:///mlflow.db"]
    E -->|joblib.dump| G["models/xgboost_calibrated.joblib"]
    G --> H["FastAPI /predict"]
    H -->|docker build| I["Docker container"]
    C --> J["notebooks/01-04<br/>EDA, cost eval, SHAP,<br/>Fairlearn, drift"]
    C -. reference slice .-> K["Evidently drift report"]
    K -->|drift over threshold| D
```

MLflow is the system of record for experiment tracking and model versioning; the API loads a static exported `joblib` artifact rather than depending on a reachable MLflow server at inference time — a deliberate separation between the training-time tracking system and the serving path.

## Drift monitoring

[`notebooks/04_drift_monitoring.ipynb`](notebooks/04_drift_monitoring.ipynb) runs Evidently's `DataDriftPreset` two ways: reference (train) vs. an untouched test slice (clean baseline, no drift — sanity check), and reference vs. a synthetically shifted slice (`LIMIT_BAL` x1.6, `AGE` +12, simulating a portfolio mix-shift) which Evidently correctly isolates to exactly those two columns. Retrain-trigger policy — aggregate drifted-column share > 50%, **or** any top-SHAP feature individually over the drift threshold — is documented in the notebook, not wired to a live automated pipeline (no live traffic source in a portfolio project).

Reports: [`reports/drift_report_test_vs_train.html`](reports/drift_report_test_vs_train.html), [`reports/drift_report_synthetic_shift.html`](reports/drift_report_synthetic_shift.html).

## Run instructions

```bash
# 1. Environment
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows; use .venv/bin/pip on Linux/Mac

# 2. Data
python src/fetch_data.py                        # pulls UCI dataset into data/raw/

# 3. Train + track + register (MLflow)
python -m src.train                              # writes models/*.joblib, mlflow.db, model_metadata.json

# 4. Notebooks (optional, for the full analysis narrative)
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

# 5. Serve
uvicorn api.main:app --reload                    # http://127.0.0.1:8000/docs

# 6. Or run the API in Docker
docker build -f docker/Dockerfile -t themis-api .
docker run -p 8000:8000 themis-api
```

> The API itself is verified working (health check, predictions, input validation all tested against a live `uvicorn` process). The Docker build was written and reviewed but not verified end-to-end in a container due to a local Docker Desktop environment issue on the dev machine unrelated to this project — worth a smoke test (`docker build` + `docker run` + `curl /health`) before relying on it.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "LIMIT_BAL": 50000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 37,
  "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
  "BILL_AMT1": 46990, "BILL_AMT2": 48233, "BILL_AMT3": 49291,
  "BILL_AMT4": 28314, "BILL_AMT5": 28959, "BILL_AMT6": 29547,
  "PAY_AMT1": 2000, "PAY_AMT2": 2019, "PAY_AMT3": 1200,
  "PAY_AMT4": 1100, "PAY_AMT5": 1069, "PAY_AMT6": 1000
}'
# -> {"default_probability":0.151,"decision":"reject","threshold_used":0.0667,"model_version":"1"}
```

## Repo layout

```
data/raw/         fetched dataset (gitignored, regenerate via src/fetch_data.py)
data/processed/   EDA plots, processed test split
notebooks/        01_eda, 02_model_and_cost_eval, 03_explainability_fairness, 04_drift_monitoring
src/              data cleaning/splitting, preprocessing, cost matrix, MLflow-tracked training
models/           calibrated model artifacts + metadata (gitignored, regenerate via src/train.py)
reports/          evaluation plots, SHAP plots, fairness plots, drift reports, results table
api/              FastAPI service (/predict, /health)
docker/           Dockerfile for the API
```

## Assumptions flagged for review

- `LGD=0.70`, `MARGIN_RATE=0.05` in [`src/cost.py`](src/cost.py) are illustrative, not fit from a real portfolio — two lines to change for a different cost ratio.
- NT$→USD conversion (1/31) used only for the "savings per 1000 loans" framing; the dataset is a 2005 Taiwanese card issuer, so treat as illustrative.
- `SEX` used as the sole fairness-audit attribute since it's the only unambiguous demographic field present.
- Cost-aware fairness mitigation (a threshold search that jointly minimizes cost subject to an equalized-odds bound) is documented as follow-up work, not implemented — the naive `ThresholdOptimizer` attempt is reported as a negative result instead.
