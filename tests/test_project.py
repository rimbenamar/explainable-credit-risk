import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app import app
from core import ART, FEATURES, bundle, explain, load_data
from monitoring.psi import psi, status


def test_data():
    x, y = load_data()
    assert x.shape == (1000, 20)
    assert y.sum() == 300


def test_additivity():
    b = bundle()
    x = pd.read_csv(ART / "test_inputs.csv").head(20)
    p, s, base = explain(b, x)
    assert s.shape == (20, 20)
    assert np.allclose(p, 1 / (1 + np.exp(-(base + s.sum(axis=1)))), atol=1e-5)


def test_psi():
    x = np.arange(100)
    assert psi(x, x) == 0
    assert psi(x, x + 200) > .25
    assert psi(np.zeros(100), np.ones(100)) > .25
    assert status(.25) == "alert"


def test_api():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        row = client.get("/sample").json()
        r = client.post("/predict", json=row)
        assert r.status_code == 200, r.text
        p = r.json()
        assert len(p["top_factors"]) == 3
        assert set(p["all_contributions"]) == set(FEATURES)
        assert 0 <= p["probability_default"] <= 1
        assert abs(p["probability_default"] - 1/(1+np.exp(-(p["base_log_odds"]+sum(p["all_contributions"].values()))))) < 1e-5
        assert abs(p["top_factors"][0]["shap"]) >= abs(p["top_factors"][1]["shap"])
        assert client.post("/predict", json={}).status_code == 422
        assert client.get("/monitoring/live").json()["status"] == "insufficient_data"
        for _ in range(29):
            assert client.post("/predict", json=row).status_code == 200
        assert len(client.get("/monitoring/live").json()["features"]) == 20


def test_verbalization(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    with TestClient(app) as client:
        row = client.get("/sample").json()
        r = client.post("/explain-text", json=row)
        assert r.status_code == 200
        assert r.json()["explanation"]["mode"] == "template"
        assert "causalité" in r.json()["explanation"]["text"]


def test_drift_scenario():
    d = pd.read_csv(ART / "drift.csv")
    assert len(d) == 40
    assert (d.query("scenario == 'shifted'").psi >= .25).sum() > (d.query("scenario == 'normal'").psi >= .25).sum()


def test_genai_contract(monkeypatch):
    import io
    import json
    import genai
    monkeypatch.setenv("OLLAMA_MODEL", "test-model")
    def fake(request, timeout):
        data = json.loads(request.data)
        assert data["model"] == "test-model"
        assert "A141" not in data["prompt"]
        assert timeout == 30
        return io.BytesIO(b'{"response":"Description test"}')
    monkeypatch.setattr(genai, "urlopen", fake)
    with TestClient(app) as client:
        r = client.post("/explain-text", json=client.get("/sample").json())
        assert r.status_code == 200
        assert r.json()["explanation"]["mode"] == "genai"


def test_dashboard_assets_and_synthesis_count(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    with TestClient(app) as client:
        html = client.get("/")
        assert html.status_code == 200
        assert "/static/styles.css" in html.text
        assert "/static/app.js" in html.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        row = client.get("/sample").json()
        assert client.post("/predict", json=row).status_code == 200
        assert client.post("/explain-text", json=row).status_code == 200
        assert client.get("/monitoring/live").json()["count"] == 1
