"""Compare held-out baseline and a controlled scenario of changed applicants."""
import json
import os
import mlflow
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from core import ART, ROOT, FEATURES, bundle, explain
from monitoring.psi import psi, status


def main():
    b = bundle()
    reference = pd.read_csv(ART / "reference_shap.csv")
    normal = pd.read_csv(ART / "test_inputs.csv")
    shifted = normal.copy()
    shifted["checking_status"] = "A11"
    shifted["duration"] = 48
    shifted["credit_amount"] = 10000
    results = []
    for scenario, frame in [("normal", normal), ("shifted", shifted)]:
        _, values, _ = explain(b, frame)
        current = pd.DataFrame(values, columns=FEATURES)
        current.to_csv(ART / f"shap_{scenario}.csv", index=False)
        for f in FEATURES:
            v = psi(reference[f], current[f])
            results.append({"scenario": scenario, "feature": f, "psi": v, "status": status(v)})
    pd.DataFrame(results).to_csv(ART / "drift.csv", index=False)
    (ART / "drift.json").write_text(json.dumps(results, indent=2))
    from evidently import Report
    from evidently.presets import DataDriftPreset
    report = Report([DataDriftPreset()])
    snapshot = report.run(current_data=current, reference_data=reference)
    snapshot.save_html(str(ART / "evidently.html"))
    pivot = pd.DataFrame(results).pivot(index="feature", columns="scenario", values="psi").sort_values("shifted", ascending=False)
    pivot.plot.bar(figsize=(12, 5), color=["#159187", "#b94b52"])
    plt.axhline(.25, color="black", linestyle="--", label="Alert threshold")
    plt.ylabel("PSI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ART / "drift.png", dpi=150)
    plt.close()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + str(ROOT / "mlflow.db")))
    with mlflow.start_run(run_id=b["version"]):
        for name in ("drift.csv", "drift.json", "drift.png", "evidently.html"):
            mlflow.log_artifact(str(ART / name), artifact_path="monitoring")
        mlflow.log_metric("shifted_alerts", sum(r["status"] == "alert" and r["scenario"] == "shifted" for r in results))
    print(pd.DataFrame(results).sort_values("psi", ascending=False).head(10))


if __name__ == "__main__":
    main()
