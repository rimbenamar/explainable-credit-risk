# Credit Risk · Explainable MLOps

> An end-to-end credit risk classification workflow with reproducible training, local and global SHAP explanations, model versioning and explanation-drift monitoring.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1-176B64)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.48-BD4061)](https://shap.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.22-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?logo=githubactions&logoColor=white)](https://docs.github.com/actions)
[![JavaScript](https://img.shields.io/badge/JavaScript-ES2020-F7DF1E?logo=javascript&logoColor=black)](https://developer.mozilla.org/docs/Web/JavaScript)

## Overview

A classifier alone cannot explain why a credit application was assigned a particular risk score. This project combines machine learning, explainable AI and MLOps in a single reproducible pipeline. The application exposes a probability estimate, signed SHAP contributions, model evaluation and an explanation-drift monitor from a self-contained browser dashboard.

The intended use is technical evaluation and experimentation, not real credit decisions. The historical target is a good/bad credit classification, used here as a proxy for default risk.

## Dashboard

![Credit Risk dashboard — live inference example](docs/dashboard.png)

## Features

- XGBoost classifier trained on a stratified partition of the German Credit dataset.
- Global feature importance and local TreeSHAP explanations, with one-hot contributions aggregated to original variables.
- MLflow experiment tracking and registry versions linked to a serialized preprocessing/model/explainer bundle.
- FastAPI inference with validation, structured top-three explanations and full additive decomposition.
- Responsive HTML, CSS and vanilla JavaScript dashboard, with readable input categories, interactive risk analysis and navigation to performance and monitoring.
- Explanation-drift monitoring using PSI and Evidently.
- Optional text synthesis with a local Ollama model; no LLM is required for core functionality.
- Automated linting, tests, Docker configuration and Codespaces configuration.

## Technology stack

| Layer | Technology | Role |
|---|---|---|
| Data | pandas, NumPy | Loading, transformation and numerical computation |
| Preprocessing | scikit-learn | Stratified splitting and one-hot encoding |
| Learning | XGBoost | Binary classification |
| Explainability | SHAP TreeExplainer | Local attribution and global importance |
| Lifecycle | MLflow / SQLite | Tracking, registry, artifacts and metadata |
| Inference | FastAPI / Uvicorn | HTTP inference and validation |
| Observability | PSI / Evidently | Explanation distribution shifts |
| Frontend | HTML5 / CSS3 / JavaScript | Local dashboard without a frontend build step |
| Quality | pytest / Ruff / GitHub Actions | Automated verification |
| Runtime | Python 3.12 / Docker | Reproducible environment |

## Architecture

```mermaid
flowchart TD
    A[German Credit dataset] --> B[Stratified split]
    B --> C[Training 600]
    B --> R[Reference 200]
    B --> T[Test 200]
    C --> P[Fit preprocessing]
    P --> X[Train XGBoost]
    X --> S[TreeExplainer]
    T --> E[Evaluate and explain]
    S --> E
    R --> F[Reference SHAP distribution]
    S --> F
    E --> M[MLflow Tracking and Registry]
    F --> M
    M --> V[Versioned inference bundle]
    V --> API[FastAPI]
    API --> UI[Dashboard]
    API --> MON[Rolling SHAP buffer]
    F --> MON
    MON --> PSI[PSI and alerts]
    PSI --> UI
    F --> EV[Evidently report]
    EV --> UI
```

The preprocessing is fitted on the training set only. The independent reference set supplies the baseline SHAP distributions; the independent test set provides evaluation and the normal monitoring scenario. Model registration and reporting are associated with the same run. No preprocessing is refitted during inference.

## Dataset and measured results

The repository includes the original German Credit Data file: 1,000 observations, 20 input variables and 300 observations in the bad-credit class. Source: Hofmann (1994), [UCI Machine Learning Repository](https://doi.org/10.24432/C5NC77), CC BY 4.0. See [the data documentation](data/README.md).

| Metric | Held-out test (200 rows) |
|---|---:|
| Accuracy | 0.745 |
| ROC AUC | 0.776 |
| Average precision | 0.599 |
| Brier score | 0.170 |
| Recall, bad-credit class | 0.533 |

The fixed 0.5 threshold is illustrative rather than optimized for the dataset's asymmetric error costs. The 28 false negatives on the held-out test make this limitation explicit. These values are measured reference results, not production guarantees.

![Global SHAP importance](artifacts/global_importance.png)

## Installation

Use **Python 3.12**, not Python 3.14. The commands below start from the root directory containing train.py and requirements.txt. All data is already included. No API key or external database is required.

### Windows (PowerShell)

Install Python 3.12 from [python.org](https://www.python.org/downloads/), with the Python launcher enabled.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m monitoring.run
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Using the environment's Python executable directly avoids PowerShell activation-policy issues. Open http://127.0.0.1:8000. In a second terminal, run:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### macOS / Linux

Install Python 3.12 using your OS package manager, the official installer or a trusted version manager. On Ubuntu with Python 3.12 available from configured repositories, install python3.12-venv if ensurepip is missing. On macOS with Homebrew, install python@3.12; if an OpenMP library error occurs, install libomp.

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py
python -m monitoring.run
python -m pytest -q
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

In another terminal, activate the same environment and run:

```bash
source .venv/bin/activate
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### GitHub Codespaces (browser only)

1. Extract the ZIP locally; upload its root files and folders into the GitHub repository, preserving paths, including .github and .devcontainer.
2. Open **Code → Codespaces → Create codespace on main**.
3. The included devcontainer selects Python 3.12. For an existing Codespace, open the command palette (Ctrl+Shift+P), choose **Codespaces: Rebuild Container** and wait for completion.
4. In the terminal:

```bash
python --version
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py
python -m monitoring.run
python -m pytest -q
python -m ruff check .
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

If a partially created .venv already exists from an older environment, rename it first (for example, mv .venv .venv-old), then recreate it. On a fresh Codespace, python --version should show 3.12.x. If it does not, verify the .devcontainer/devcontainer.json file is committed and rebuild.

Open the **Ports** panel and follow port 8000. In another terminal:

```bash
source .venv/bin/activate
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
```

Open port 5000. Keep both ports private. Stop servers with Ctrl+C, and stop the Codespace when finished. [Codespaces rebuild documentation](https://docs.github.com/en/codespaces/developing-in-a-codespace/rebuilding-the-container-in-a-codespace).

### Docker

```bash
docker build -t credit-risk .
docker run --rm -p 8000:8000 credit-risk
```

The container trains and generates monitoring artifacts before starting the dashboard. The simple Docker command serves the application only; use the local instructions for the separate MLflow UI.

## Application workflow

| Screen | What to do |
|---|---|
| Analyse de crédit | Load the example, adjust the 20 fields, analyze and inspect the top three factors. |
| Performance & SHAP | Review test metrics, confusion matrix and global SHAP plots. |
| Monitoring | Compare normal and shifted scenarios, open Evidently and refresh the live window. |
| Documentation API | Inspect and test the endpoints through Swagger. |
| MLflow | Explore training runs, registered versions and their linked explainer artifacts. |

The optional synthesis button displays a deterministic explanation by default. To use a real local language model, run Ollama separately and set OLLAMA_MODEL to an installed model name before launching the API. Generated text is advisory and must be checked against the structured contributions. The default dashboard requires no LLM.

## API reference

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Loaded run identifier |
| GET | /schema | Feature types, categories and numerical bounds |
| GET | /sample | Valid full example input |
| POST | /predict | Probability, class, base log-odds, top three and all SHAP contributions |
| POST | /explain-text | Structured prediction and textual synthesis |
| GET | /monitoring/live | Rolling explanation drift, minimum 30 and maximum 500 predictions |
| GET | /results/{name} | Allowlisted evaluation artifacts |
| GET | /docs | Swagger UI |

With the server running:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @artifacts/sample.json
```

On Windows, use curl.exe instead of curl. Swagger also accepts the full example object from /sample.

### Interpretation contract

The SHAP values explain the raw XGBoost margin in log-odds: base + sum(all contributions) = margin; sigmoid(margin) = probability. Positive contributions increase the margin and negative ones decrease it. The top three are ranked by absolute magnitude. Contributions describe the fitted model; they are not causal effects.

## Monitoring

The PSI uses signed SHAP values with reference quantile bins, smoothing and infinite outer boundaries. The illustrative thresholds are:

| PSI | Interpretation |
|---|---|
| < 0.10 | Stable |
| 0.10 to < 0.25 | Watch |
| ≥ 0.25 | Alert |

The shifted scenario fixes checking status, duration and credit amount. In the measured baseline, the normal scenario has zero alerts and the shifted scenario has 16. Evidently uses its own statistical method; results need not be identical.

![Measured explanation drift](artifacts/drift.png)

The live API keeps a rolling in-memory window of /predict calls, evaluated against the reference explanations. Text synthesis does not double-count a prediction. Restarting the service clears the window. A drift alert is a signal to investigate, not proof of reduced accuracy.

## MLflow

Each training run logs hyperparameters, test metrics, SHAP plots, the preprocessing/model/explainer bundle, and reference contributions. The model registry entry CreditDefaultXAI includes a tag pointing to the explanation bundle. Monitoring results are logged into the same run. Open the experiment Credit-XAI and inspect Artifacts, then inspect the model registry.

## Repository layout

```text
.
├── .devcontainer/          # Python 3.12 Codespaces configuration
├── .github/workflows/      # CI pipeline
├── data/                   # Original dataset and source metadata
├── artifacts/              # Measured plots, reports and examples
├── static/                 # HTML, CSS, vanilla JS dashboard
├── monitoring/             # PSI and Evidently
├── tests/                  # API and XAI contract tests
├── notebooks/              # Reproducible exploration
├── docs/                   # Report and demonstration guide
├── train.py                # Training and model registration
├── core.py                 # Shared inference contract
├── app.py                  # FastAPI application
├── genai.py                # Optional synthesis module
├── Dockerfile
└── requirements.txt
```

The training command recreates the ignored model bundle and SQLite tracking database. They are not required in version control. To run the notebook or regenerate the PDF, install requirements-dev.txt.

## Quality checks

```bash
python -m ruff check .
python -m pytest -q
```

The CI workflow installs pinned dependencies, trains the model, runs monitoring and checks the API, additivity, drift and input validation. See docs/verification.md for the locally completed validation and its limits.

## Limitations

Historical data, a small sample, potentially discriminatory attributes, calibration uncertainty, an illustrative decision threshold and in-memory monitoring limit real-world applicability. No automated lending decisions should be based on this system. Real deployment would require fairness and calibration evaluation, privacy safeguards, persistent telemetry, and governance review.

## References

- [German Credit Data — UCI](https://doi.org/10.24432/C5NC77)
- [SHAP documentation](https://shap.readthedocs.io/)
- [MLflow documentation](https://mlflow.org/docs/)
- [Evidently documentation](https://docs.evidentlyai.com/)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
