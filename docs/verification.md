# Verification

Validated locally with Python 3.12:

- XGBoost training, held-out evaluation and SHAP generation: successful.
- MLflow registry, linked explainer bundle and monitoring artifacts: generated.
- PSI scenario evaluation: zero normal alerts, 16 shifted alerts.
- Evidently HTML report: generated.
- Ruff: all checks passed.
- pytest: 8 passed (data contract, SHAP additivity, PSI, API, validation, synthesis, static assets, no duplicate synthesis telemetry).
- Chromium browser test against running FastAPI: 20 inputs, actual inference, three factors, synthesis, changed duration (18 to 48 months; probability 40.5% to 46.4%), performance view, monitoring scenario filter, mobile viewport 390px without horizontal page overflow, no uncaught JS errors.
- JavaScript syntax: node --check static/app.js passed.
- Screenshot: actual Chromium capture of the running dashboard, not a mockup.

Not run in this validation environment: Docker build, GitHub Actions, remote Codespaces container creation, native Windows/macOS installations, real Ollama generation. Their configuration and instructions are provided; the optional model is not necessary for normal operation.
