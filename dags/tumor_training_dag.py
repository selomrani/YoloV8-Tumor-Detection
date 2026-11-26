from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from yolov8_tumor_detection import train

try:
    from airflow.sdk import dag, task
except ImportError:
    from airflow.decorators import dag, task

DATA_YAML = PROJECT_ROOT / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"
EVAL_DIR = PROJECT_ROOT / "evaluation"


@dag(
    dag_id="yolov8_tumor_training",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["yolov8", "tumor"],
)
def tumor_training():
    @task
    def validate_data() -> str:
        if not DATA_YAML.is_file():
            raise FileNotFoundError(f"missing dataset config: {DATA_YAML}")

        config = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8")) or {}
        root = Path(config.get("path") or ".")
        if not root.is_absolute():
            root = (DATA_YAML.parent / root).resolve()

        splits = [config[key] for key in ("train", "val", "test") if config.get(key)]
        if not splits:
            raise ValueError(f"no splits defined in {DATA_YAML}")

        missing = [str(root / split) for split in splits if not (root / split).exists()]
        if missing:
            raise FileNotFoundError(f"missing dataset splits: {missing}")
        return str(DATA_YAML)

    @task
    def train_models(data_yaml: str) -> list[dict]:
        return train.train_variants(data=data_yaml, project=str(RUNS_DIR))

    @task
    def evaluate_model(runs: list[dict], data_yaml: str) -> dict:
        best = train.best_run(runs)
        weights = best["best_weights"]

        metrics = YOLO(weights).val(
            data=data_yaml,
            split="test",
            project=str(RUNS_DIR),
            name="evaluate",
            verbose=False,
        )

        box = metrics.box
        lines = [
            f"Evaluated on test split with {weights}",
            "",
            f"all: P={box.mp:.3f} R={box.mr:.3f} mAP50={box.map50:.3f} mAP50-95={box.map:.3f}",
        ]
        for index, class_id in enumerate(box.ap_class_index):
            name = str(metrics.names[int(class_id)]).lower().replace(" ", "")
            lines.append(
                f"{name}: P={box.p[index]:.3f} R={box.r[index]:.3f} "
                f"mAP50={box.ap50[index]:.3f} mAP50-95={box.ap[index]:.3f}"
            )

        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        (EVAL_DIR / "test_metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        return {
            "best_weights": weights,
            "metrics": {
                "precision": float(box.mp),
                "recall": float(box.mr),
                "mAP50": float(box.map50),
                "mAP50-95": float(box.map),
            },
        }

    @task
    def register_model(result: dict) -> str:
        return train.register_best(result["best_weights"])

    data = validate_data()
    runs = train_models(data)
    result = evaluate_model(runs, data)
    register_model(result)


tumor_training()
