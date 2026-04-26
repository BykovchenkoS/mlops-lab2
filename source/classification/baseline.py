from pathlib import Path

import mlflow
from ultralytics import YOLO

from .config import (
    DEFAULT_MODEL, YOLO_DEVICE, MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_BASELINE,
)
from .evaluation import validate_dataset, evaluate_model
from .metrics_io import save_metrics
from .plots import generate_heatmap
from .minio_utils import upload_experiment_artifacts


def run_baseline(dataset_path: str | Path, stage: str) -> dict:
    dataset_path = Path(dataset_path)
    print(f"\n{'='*50}")
    print(f"BASELINE  [{stage}]")
    print(f"{'='*50}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_BASELINE)

    with mlflow.start_run(run_name=f"baseline_{stage}"):
        # params
        mlflow.log_params({
            "stage": stage,
            "model": DEFAULT_MODEL,
            "device": YOLO_DEVICE,
            "dataset": str(dataset_path),
        })

        # validate
        counts = validate_dataset(dataset_path)
        mlflow.log_metrics({"train_images": float(counts["train_count"]),
                            "val_images": float(counts["val_count"])})

        # load & evaluate
        model = YOLO(DEFAULT_MODEL)
        metrics = evaluate_model(model, dataset_path, f"baseline_{stage}")
        metrics["stage"] = stage
        metrics["model_type"] = "baseline"

        # log to MLflow
        mlflow.log_metrics({
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "map50": metrics["map50"],
            "map50_95": metrics["map50_95"],
        })
        for cls, ap in metrics["per_class_ap"].items():
            mlflow.log_metric(f"ap_{cls}", ap)

        # save artefacts
        save_metrics(metrics, stage, "baseline")
        hm = generate_heatmap(metrics, stage)
        if hm:
            try:
                mlflow.log_artifact(str(hm))
            except Exception as exc:
                print(f"[WARN] MLflow heatmap artifact failed (non-fatal): {exc}")
        try:
            upload_experiment_artifacts(f"{stage}_baseline")
        except Exception as exc:
            print(f"[WARN] Experiment artifacts upload failed (non-fatal): {exc}")

        print(f"\n[SUMMARY] Baseline [{stage}]")
        print(f"  Precision : {metrics['precision']:.4f}")
        print(f"  Recall    : {metrics['recall']:.4f}")
        print(f"  mAP50     : {metrics['map50']:.4f}")
        print(f"  mAP50-95  : {metrics['map50_95']:.4f}")
        print(f"  MLflow run: {mlflow.active_run().info.run_id}")

    return metrics
