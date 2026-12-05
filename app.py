"""API and local demonstration dashboard. Academic prototype only."""
from contextlib import asynccontextmanager
from threading import Lock
from collections import deque
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from core import ART, ROOT, FEATURES, bundle, predict, schema
from monitoring.psi import psi, status
from genai import verbalize


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = bundle()
    app.state.schema = schema()
    app.state.reference = pd.read_csv(ART / "reference_shap.csv")
    app.state.recent = deque(maxlen=500)
    app.state.lock = Lock()
    yield


app = FastAPI(title="Credit XAI", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def dashboard():
    return FileResponse(ROOT / "static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.bundle["version"]}


@app.get("/schema")
def input_schema():
    return app.state.schema


@app.get("/sample")
def sample():
    return FileResponse(ART / "sample.json", media_type="application/json")


@app.get("/results/{name}")
def results(name: str):
    if name not in {"metrics.json", "drift.json", "global_importance.png", "shap_summary.png", "local_waterfall.png", "evidently.html"}:
        raise HTTPException(404, "Unknown result")
    return FileResponse(ART / name)


def validated_prediction(row: dict):
    if set(row) != set(FEATURES):
        raise HTTPException(422, "Exactly the 20 documented features are required")
    for f, spec in app.state.schema.items():
        v = row[f]
        if spec["type"] == "number":
            if type(v) is not int or not spec["min"] <= v <= spec["max"]:
                raise HTTPException(422, f"Invalid integer/range: {f}")
        elif not isinstance(v, str) or v not in spec["choices"]:
            raise HTTPException(422, f"Unknown category: {f}")
    return predict(app.state.bundle, row)


@app.post("/predict")
def prediction(row: dict):
    result = validated_prediction(row)
    with app.state.lock:
        app.state.recent.append(result["all_contributions"])
    return result


@app.get("/monitoring/live")
def live_monitor():
    with app.state.lock:
        current = pd.DataFrame(list(app.state.recent))
    if len(current) < 30:
        return {"count": len(current), "status": "insufficient_data", "minimum": 30}
    ref = app.state.reference
    scores = {f: psi(ref[f], current[f]) for f in FEATURES}
    return {"count": len(current), "features": [{"feature": f, "psi": s, "status": status(s)} for f, s in sorted(scores.items(), key=lambda kv: -kv[1])]}


@app.post("/explain-text")
def explain_text(row: dict):
    result = validated_prediction(row)
    try:
        return {"explanation": verbalize(result), "prediction": result}
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "Optional local language model unavailable") from exc
