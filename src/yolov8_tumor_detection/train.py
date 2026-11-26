import csv
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
from ultralytics import YOLO, settings

settings.update({"mlflow": True})

os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5001")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "Yolo_tumor_detection")

VARIANT_LIST = ["yolov8n", "yolov8s", "yolov8m"]

PARAMS = {
    "epochs": 100,
    "batch": 16,
    "imgsz": 640,
    "lr0": 0.001,
    "optimizer": "SGD",
    "patience": 20,
    "amp": True,
    "save_period": 10,
}


def train_variants(variants=None, params=None, data="data.yaml", project="runs", experiment=None):
    variants = list(variants) if variants else list(VARIANT_LIST)
    params = dict(PARAMS if params is None else params)
    mlflow.set_experiment(experiment or os.environ["MLFLOW_EXPERIMENT_NAME"])

    runs = []
    for variant in variants:
        with mlflow.start_run(run_name=variant):
            mlflow.log_param("yolov8_variant", variant)
            mlflow.log_params(params)

            model = YOLO(f"{variant}.pt")
            model.train(data=data, project=project, name=variant, **params)

            save_dir = Path(model.trainer.save_dir)
            runs.append(
                {
                    "variant": variant,
                    "save_dir": str(save_dir),
                    "best_weights": str(Path(model.trainer.best)),
                }
            )
    return runs


def best_run(runs):
    scored = []
    for run in runs:
        results = Path(run["save_dir"]) / "results.csv"
        if not results.is_file():
            continue

        rows = list(csv.reader(results.read_text(encoding="utf-8").splitlines()))
        if len(rows) < 2:
            continue

        header = [cell.strip() for cell in rows[0]]
        column = next((i for i, cell in enumerate(header) if cell.startswith("metrics/mAP50-95")), None)
        if column is None:
            continue

        values = []
        for row in rows[1:]:
            if len(row) <= column:
                continue
            try:
                values.append(float(row[column]))
            except ValueError:
                continue
        if values:
            scored.append((max(values), run))

    if not scored:
        raise RuntimeError("no training results found")
    return max(scored, key=lambda item: item[0])[1]


def register_best(weights, model_name="yolo_tumor_detector", experiment=None):
    experiment = experiment or os.environ["MLFLOW_EXPERIMENT_NAME"]
    mlflow.set_experiment(experiment)

    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise RuntimeError(f"MLflow experiment not found: {experiment}")

    best = client.search_runs(
        [exp.experiment_id],
        order_by=["metrics.`metrics/mAP50-95B` DESC"],
        max_results=1,
    )
    if not best:
        raise RuntimeError("no MLflow runs to register")

    with mlflow.start_run(run_id=best[0].info.run_id):
        model_info = mlflow.pytorch.log_model(
            YOLO(str(weights)).model, name="model", serialization_format="pickle"
        )

    version = mlflow.register_model(model_info.model_uri, model_name)
    client.set_registered_model_alias(model_name, "champion", version.version)
    return version.version


def main() -> None:
    runs = train_variants()
    best = best_run(runs)
    register_best(best["best_weights"])


if __name__ == "__main__":
    main()
