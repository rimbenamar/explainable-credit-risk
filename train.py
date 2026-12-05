"""Train, evaluate, log global/local explanations and register model."""
import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, confusion_matrix, classification_report, brier_score_loss
from xgboost import XGBClassifier
from core import ART, ROOT, FEATURES, NUM, CAT, load_data, encode, explain, predict


def main():
    ART.mkdir(exist_ok=True)
    X, y = load_data()
    Xdev, Xtest, ydev, ytest = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    Xtrain, Xref, ytrain, _ = train_test_split(Xdev, ydev, test_size=.25, stratify=ydev, random_state=42)
    prep = ColumnTransformer([("num", "passthrough", NUM), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    prep.fit(Xtrain)
    xt = encode(prep, Xtrain)
    model = XGBClassifier(n_estimators=180, max_depth=3, learning_rate=.04, subsample=.85, colsample_bytree=.85, random_state=42, n_jobs=2, eval_metric="logloss")
    model.fit(xt, ytrain)
    explainer = shap.TreeExplainer(model, model_output="raw")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + str(ROOT / "mlflow.db")))
    mlflow.set_experiment("Credit-XAI")
    with mlflow.start_run() as run:
        b = {"preprocessor": prep, "model": model, "explainer": explainer, "version": run.info.run_id}
        prob, vals, base = explain(b, Xtest)
        metrics = {"roc_auc": roc_auc_score(ytest, prob), "pr_auc": average_precision_score(ytest, prob), "accuracy": accuracy_score(ytest, prob >= .5), "brier": brier_score_loss(ytest, prob)}
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"train": len(Xtrain), "reference": len(Xref), "test": len(Xtest)}, "splits.json")
        metrics.update({"confusion_matrix": confusion_matrix(ytest, prob >= .5).tolist(), "classification_report": classification_report(ytest, prob >= .5, output_dict=True, zero_division=0)})
        (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
        importance = pd.Series(np.abs(vals).mean(axis=0), index=FEATURES).sort_values(ascending=False)
        importance.to_csv(ART / "global_importance.csv", header=["mean_abs_shap"])
        shap.plots.beeswarm(shap.Explanation(values=vals, base_values=base, data=Xtest.to_numpy(), feature_names=FEATURES), max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(ART / "shap_summary.png", dpi=160, bbox_inches="tight")
        plt.close()
        importance.head(12).sort_values().plot.barh(color="#194c70", figsize=(8, 5))
        plt.xlabel("Mean absolute SHAP (log-odds)")
        plt.tight_layout()
        plt.savefig(ART / "global_importance.png", dpi=160)
        plt.close()
        registered = mlflow.xgboost.log_model(model, artifact_path="model", registered_model_name="CreditDefaultXAI", input_example=xt.head(3))
        b["registry_version"] = registered.registered_model_version
        row = Xtest.iloc[0].to_dict()
        local = predict(b, row)
        (ART / "local_example.json").write_text(json.dumps(local, indent=2))
        shap.plots.waterfall(shap.Explanation(values=vals[0], base_values=base[0], feature_names=FEATURES), max_display=10, show=False)
        plt.savefig(ART / "local_waterfall.png", dpi=160, bbox_inches="tight")
        plt.close()
        _, reference, _ = explain(b, Xref)
        pd.DataFrame(reference, columns=FEATURES).to_csv(ART / "reference_shap.csv", index=False)
        Xref.to_csv(ART / "reference_inputs.csv", index=False)
        Xtest.to_csv(ART / "test_inputs.csv", index=False)
        schema = {c: {"type": "number", "min": int(X[c].min()), "max": int(X[c].max())} if c in NUM else {"type": "category", "choices": sorted(X[c].unique().tolist())} for c in FEATURES}
        (ART / "schema.json").write_text(json.dumps(schema, indent=2))
        (ART / "sample.json").write_text(json.dumps(row, indent=2))
        joblib.dump(b, ART / "bundle.joblib")
        mlflow.MlflowClient().set_model_version_tag("CreditDefaultXAI", registered.registered_model_version, "explainer_bundle", f"runs:/{run.info.run_id}/xai/bundle.joblib")
        for name in ("bundle.joblib", "metrics.json", "global_importance.csv", "global_importance.png", "shap_summary.png", "local_example.json", "local_waterfall.png", "reference_shap.csv", "schema.json"):
            mlflow.log_artifact(str(ART / name), artifact_path="xai")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
