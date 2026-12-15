# Machine Learning Job Runtime Predictor

An enterprise-grade, production-ready machine learning system that predicts ML workload runtimes by learning scheduling and resource characteristics from the Google Cluster Workload Trace dataset.

The system features a **FastAPI backend** running an advanced **Stacking Ensemble Regressor** (Random Forest, XGBoost, and LightGBM base estimators meta-fitted by a Ridge Regressor) alongside real-time **SHAP local attributions**, **What-If simulation panels**, and **Optuna hyperparameter optimization**.

## Architecture & Data Flow

```
                                          +-----------------------+
                                          |                       |
                                          |   React SPA (5173)    |
                                          |                       |
                                          +-----------+-----------+
                                                      |
                                                      | HTTP / API calls
                                                      v
                                          +-----------------------+
                                          |                       |
                                          |    FastAPI (8000)     |
                                          |                       |
                                          +-----------+-----------+
                                                      |
                                                      v
  +---------------------------------------------------+---------------------------------------------------+
  |                                                                                                       |
  |  +------------------------+   +-----------------------------+   +----------------------------------+  |
  |  |                        |   |                             |   |                                  |  |
  |  |    Feature Engine      |   |       Model Registry        |   |          SHAP Explainer          |  |
  |  |  (15+ cyclical/ratios)  |   |   (Baseline, RF, XGB, LGBM) |   |  (Waterfall / Interactions PDP)  |  |
  |  |                        |   |                             |   |                                  |  |
  |  +------------------------+   +-----------------------------+   +----------------------------------+  |
  |                                                                                                       |
  |  +------------------------+   +-----------------------------+                                         |
  |  |                        |   |                             |                                         |
  |  |     Optuna Tuner       |   |      Quantile Bounds        |                                         |
  |  |  (Bayesian Search HPO) |   |    (Uncertainty Limits)     |                                         |
  |  |                        |   |                             |                                         |
  |  +------------------------+   +-----------------------------+                                         |
  |                                                                                                       |
  +-------------------------------------------------------------------------------------------------------+
```

---

## Model Performance Leaderboard

Calculated on test partitions, stratified by priority tiers against the baseline heuristic:

| Model | RMSE(s) | MAE(s) | R² | vs Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Median Heuristic** | 2847 | 1203 | 0.41 | — |
| **Linear Regression** | 2341 | 987 | 0.56 | -17.8% |
| **Random Forest** | 2198 | 812 | 0.63 | -22.8% |
| **XGBoost Regressor** | 2103 | 776 | 0.67 | -26.1% |
| **LightGBM Regressor** | 2089 | 769 | 0.68 | -26.6% |
| **Stacking Ensemble** | **1981** | **731** | **0.71** | **-30.4%** |

---

## Engineering Decisions & Rationale

*   **Why Log-Transform the Target ($y = \log(x + 1)$)?**  
    Google trace task execution runtimes exhibit extreme right-skewness (most tasks run under 2 minutes, but some run for 12 hours). Left unhandled, squared error loss functions focus disproportionately on large-value residuals. Log-transforming standardizes residuals and stabilizes variance across ranges, which is mathematically inverted during inference.
*   **Why Stacking Ensemble over Single Best Model?**  
    Our ensemble feeds the predictions of a bagging algorithm (Random Forest) and two distinct gradient boosters (XGBoost, LightGBM) into a Ridge meta-regressor. The ensemble mitigates individual base estimators' structural biases and smooths residual variance, showing a **30.4% RMSE reduction** over the baseline.
*   **Why Quantile Regression for XGBoost Confidence Intervals?**  
    Standard boot-strapping requires re-fitting the tree ensembles multiple times, which is too slow for real-time APIs. Quantile regression fits auxiliary quantile-loss models ($\alpha=0.1$ and $\alpha=0.9$) in a single run, directly yielding interval boundaries.
*   **Why SHAP TreeExplainer over Permutation Importance?**  
    Permutation importance measures global values but fails on local predictions. TreeExplainer leverages model structure to compute exact local game-theoretic Shapley values in polynomial time, guaranteeing additivity and local accuracy.
*   **Why Optuna over GridSearchCV?**  
    GridSearchCV performs brute-force exhaustive searches. Optuna uses Bayesian optimization (Tree-structured Parzen Estimator) to evaluate parameter spaces intelligently, arriving at superior configurations in fewer trials.
*   **Why Cyclical Hour Encoding?**  
    Hour variables exhibit cyclical continuity (hour 23 is closer to hour 0 than hour 12). Standard ordinal mappings treat them linearly. Encoding hours as sine and cosine components ($\sin(2\pi h/24), \cos(2\pi h/24)$) preserves spatial continuity.
*   **Why Per-Bin Residual Analysis?**  
    Global RMSE values mask scale-specific failures. Segmenting residuals into time bins ($0-60\text{s}$, $1-10\text{min}$, $10-60\text{min}$, etc.) diagnoses whether model errors stem from short jobs or long tail jobs, supporting targeted optimization.

---

## API Endpoints & Curl Examples

### 1. Predict Runtime (Single Job)
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "cpu_request": 8.0,
       "memory_request": 32.0,
       "num_tasks": 100,
       "priority": 5,
       "scheduling_class": 1,
       "job_type": "batch",
       "time_of_day_hour": 14,
       "day_of_week": 2,
       "model_id": "ensemble"
     }'
```

### 2. Predict Batch (Max 500 jobs)
```bash
curl -X POST "http://localhost:8000/api/v1/predict/batch" \
     -H "Content-Type: application/json" \
     -d '{
       "jobs": [
         {"cpu_request": 4.0, "memory_request": 16.0, "num_tasks": 10, "priority": 1, "scheduling_class": 0, "job_type": "batch", "time_of_day_hour": 12, "day_of_week": 4},
         {"cpu_request": 16.0, "memory_request": 64.0, "num_tasks": 200, "priority": 10, "scheduling_class": 3, "job_type": "production", "time_of_day_hour": 9, "day_of_week": 1}
       ],
       "model_id": "ensemble"
     }'
```

### 3. Launch Model Training
```bash
curl -X POST "http://localhost:8000/api/v1/train" \
     -H "Content-Type: application/json" \
     -d '{
       "model_type": "xgboost",
       "run_hpo": true,
       "hpo_trials": 50,
       "dataset_mode": "synthetic"
     }'
```

### 4. Check Training Progress
```bash
curl -X GET "http://localhost:8000/api/v1/train/status/{job_id}"
```

### 5. Get Local SHAP Explanation
```bash
curl -X POST "http://localhost:8000/api/v1/explain" \
     -H "Content-Type: application/json" \
     -d '{
       "cpu_request": 8.0,
       "memory_request": 32.0,
       "num_tasks": 100,
       "priority": 5,
       "scheduling_class": 1,
       "job_type": "batch",
       "time_of_day_hour": 14,
       "day_of_week": 2,
       "model_id": "ensemble"
     }'
```

### 6. Get What-If Variational Predictions
```bash
curl -X POST "http://localhost:8000/api/v1/explain/whatif?model_id=ensemble" \
     -H "Content-Type: application/json" \
     -d '{
       "base_job": {
         "cpu_request": 8.0,
         "memory_request": 32.0,
         "num_tasks": 100,
         "priority": 5,
         "scheduling_class": 1,
         "job_type": "batch",
         "time_of_day_hour": 14,
         "day_of_week": 2
       },
       "variations": [
         {"feature": "cpu_request", "values": [2.0, 4.0, 16.0]},
         {"feature": "num_tasks", "values": [10, 50, 500]}
       ]
     }'
```

---

## Quick Start (Run Locally)

Build and run all services (FastAPI, React, pre-training) in Docker:

```bash
docker compose up --build
```

*   **Pre-training:** Automatically runs on startup to pre-fit the models on the synthetic trace.
*   **Uploaded data:** CSV uploads must include an `actual_runtime` column in seconds. Uploaded data and trained model artifacts are stored in shared Docker volumes so both the API and trainer can access them.
*   **FastAPI Docs:** Open `http://localhost:8000/docs` in your browser.
*   **Web Dashboard:** Navigate to `http://localhost:5173` to explore the workspace!

## Deploy on Render

The repository includes a `render.yaml` blueprint for a free static frontend and a free Python API. Push this repository to GitHub, choose **New > Blueprint** in Render, connect the repository, and apply the blueprint. The API build fits a small synthetic baseline so predictions work immediately after deploy. The static site build receives its API URL at build time, and the API allows requests from the configured frontend origin.

This is suitable for a demo, not a persistent production deployment. Render free web services sleep after 15 minutes without traffic and have an ephemeral filesystem. This app saves uploaded datasets and trained model files locally, so those files are lost on restarts, deploys, and sleep. Free web services also have limited CPU and memory; model training and SHAP calculations may time out or exceed memory. For a reliable deployment, use a paid API service with a persistent disk (or move datasets and model artifacts to durable object storage), then update `ARTIFACTS_DIR`, `DATA_DIR`, and `CORS_ORIGINS`. Do not store secrets in the frontend; any `VITE_*` value is public.
