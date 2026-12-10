"""LR1 baseline on raw CSV; LR2/3 comparisons on an immutable processed version."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_files import RAW, REPORTS, ROOT, V1, digest, write_json, write_text
from data_preparation import load_xy, preprocessing

SEED = 42
NAME = "CustomerChurnClassifier"


def train(kind, split):
    x_train, x_test, y_train, y_test = split
    classifier = (LogisticRegression(max_iter=1000, random_state=SEED) if kind == "logistic_regression"
                  else RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1))
    model = Pipeline([("features", preprocessing()), ("classifier", classifier)])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = dict(accuracy=accuracy_score(y_test, predictions),
                   precision=precision_score(y_test, predictions, zero_division=0),
                   recall=recall_score(y_test, predictions, zero_division=0),
                   f1=f1_score(y_test, predictions, zero_division=0),
                   roc_auc=roc_auc_score(y_test, probabilities))
    return model, metrics


def export(model, filename):
    path = ROOT / "models" / filename
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        joblib.dump(model, stream)
    os.replace(stream.name, path)


def experiments(split, provenance):
    import mlflow
    import mlflow.sklearn

    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow_vlasiuk.db'}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("customer-churn-vlasiuk")
    runs = []
    for kind in ("logistic_regression", "random_forest"):
        with mlflow.start_run(run_name=kind) as run:
            model, metrics = train(kind, split)
            mlflow.log_params(dict(**provenance, model_type=kind, test_size=.2, random_state=SEED))
            mlflow.log_params({f"classifier_{k}": v for k, v in model["classifier"].get_params().items()})
            mlflow.log_metrics(metrics)
            mlflow.log_dict(metrics, "metrics.json")
            mlflow.sklearn.log_model(model, artifact_path="model", input_example=split[0].head(2))
            runs.append((kind, run.info.run_id, metrics, model))
            print(kind, run.info.run_id, metrics, flush=True)
    kind, run_id, metrics, winner = max(runs, key=lambda entry: entry[2]["roc_auc"])
    registered = mlflow.register_model(f"runs:/{run_id}/model", NAME)
    export(winner, "latest_model.joblib")
    write_json(REPORTS / "latest_metrics.json", dict(**provenance, **metrics, model_type=kind,
               run_id=run_id, registry_version=registered.version))
    lines = ["# Вибір моделі", "", "Критерій — ROC-AUC на спільній стратифікованій тестовій вибірці. "
             "Він оцінює ранжування ризику за різних порогів. За рівності залишається логістична регресія.",
             "", "| Модель | Run ID | ROC-AUC | Recall |", "|---|---|---:|---:|"]
    for name, rid, scores, _ in runs:
        lines.append(f"| {name} | {rid} | {scores['roc_auc']:.5f} | {scores['recall']:.5f} |")
    lines.extend(["", f"Зареєстровано {NAME}, версія {registered.version}. Обрана модель — {kind}."])
    write_text(REPORTS / "model_selection.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", action="store_true", help="Compare two models on processed data in MLflow")
    parser.add_argument("--processed", type=Path, default=V1)
    args = parser.parse_args()
    path = args.processed if args.experiments else RAW
    data_hash = digest(path)
    version = "raw"
    if args.experiments:
        meta = json.loads(path.with_name(path.stem + "_metadata.json").read_text())
        if data_hash != meta["processed_sha256"]:
            raise ValueError("Processed CSV differs from the version metadata")
        version = meta["version"]
    x, y = load_xy(path)
    split = train_test_split(x, y, test_size=.2, stratify=y, random_state=SEED)
    provenance = dict(data_version=version, data_sha256=data_hash, train_rows=len(split[0]), test_rows=len(split[1]))
    if args.experiments:
        experiments(split, provenance)
    else:
        model, metrics = train("logistic_regression", split)
        export(model, "baseline_model.joblib")
        write_json(REPORTS / "baseline_metrics.json", dict(**provenance, **metrics))
        print(provenance, metrics)


if __name__ == "__main__":
    main()
