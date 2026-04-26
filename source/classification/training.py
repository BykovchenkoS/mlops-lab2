from pathlib import Path

import mlflow
from ultralytics import YOLO

from .config import (
    YOLO_DEVICE, MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_REFINED,
)
from .evaluation import validate_dataset, ensure_yolo_yaml, evaluate_model
from .metrics_io import save_metrics
from .plots import generate_training_plots, generate_heatmap
from .minio_utils import upload_model_to_minio, upload_experiment_artifacts


def run_refined(
    dataset_path: str | Path,
    epochs: int = 25,
    stage: str = "refined",
    model_weights: str = "yolov8n.pt",
    imgsz: int = 640,
    batch: int = 4,
    patience: int = 5,
    freeze: int = 0,
    lr0: float = 0.01,
    extra_augment: bool = False,
    experiment_name: str | None = None,
    model_type: str = "refined",
) -> dict:
    dataset_path = Path(dataset_path)
    exp_name = experiment_name or MLFLOW_EXPERIMENT_REFINED

    print(f"\n{'='*50}")
    print(f"REFINED/TRAIN  [{stage}]  epochs={epochs}")
    print(f"{'='*50}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(exp_name)

    with mlflow.start_run(run_name=f"{stage}_{epochs}ep"):
        # params
        mlflow.log_params({
            "stage": stage,
            "model": model_weights,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": YOLO_DEVICE,
            "patience": patience,
            "freeze": freeze,
            "lr0": lr0,
            "extra_augment": extra_augment,
            "dataset": str(dataset_path),
        })

        # validate
        counts = validate_dataset(dataset_path)
        mlflow.log_metrics({"train_images": float(counts["train_count"]),
                            "val_images": float(counts["val_count"])})

        yaml_path = ensure_yolo_yaml(dataset_path)

        train_output_dir = Path("runs/detect/experiments") / f"yolo_{stage}"
        best_path = train_output_dir / "weights" / "best.pt"

        if best_path.exists():
            # SKIP weights already exist
            print(f"[*] Found existing weights at {best_path}, skipping training")
            results_dir = train_output_dir
            results = None
        else:
            # TRAIN
            model = YOLO(model_weights)

            print(f"[*] Training for {epochs} epochs (imgsz={imgsz}) ...")
            results = model.train(
                data=str(yaml_path),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                device=YOLO_DEVICE,
                project="experiments",
                name=f"yolo_{stage}",
                exist_ok=True,
                verbose=True,
                patience=patience,
                freeze=freeze,
                lr0=lr0,
                mosaic=True,
                mixup=extra_augment,
                hsv_h=0.015 if not extra_augment else 0.04,
                hsv_s=0.7 if not extra_augment else 0.9,
                hsv_v=0.4 if not extra_augment else 0.6,
            )
            results_dir = Path(results.save_dir)
            best_path = results_dir / "weights" / "best.pt"

        # training plots
        if results is not None:
            plot_path = generate_training_plots(results_dir, stage)
            if plot_path:
                mlflow.log_artifact(str(plot_path))

        # oad best checkpoint
        if not best_path.exists():
            raise FileNotFoundError(
                f"Training failed — {best_path} not found"
            )

        # upload model to MinIO (non-fatal)
        minio_uri = ""
        try:
            minio_uri = upload_model_to_minio(best_path, stage)
            mlflow.log_param("minio_model_path", minio_uri)
        except Exception as exc:
            print(f"[WARN] MinIO upload failed (non-fatal): {exc}")
            mlflow.log_param("minio_model_path", f"FAILED: {exc}")

        try:
            mlflow.log_artifact(str(best_path))
        except Exception as exc:
            print(f"[WARN] MLflow artifact log failed (non-fatal): {exc}")

        # evaluate best model
        best_model = YOLO(str(best_path))
        metrics = evaluate_model(best_model, dataset_path, f"refined_{stage}")
        metrics["stage"] = stage
        metrics["model_type"] = model_type
        metrics["epochs"] = epochs
        if minio_uri:
            metrics["minio_model_path"] = minio_uri

        # log final metrics
        try:
            mlflow.log_metrics({
                "final_precision": metrics["precision"],
                "final_recall": metrics["recall"],
                "final_map50": metrics["map50"],
                "final_map50_95": metrics["map50_95"],
            })
            for cls, ap in metrics["per_class_ap"].items():
                mlflow.log_metric(f"final_ap_{cls}", ap)
        except Exception as exc:
            print(f"[WARN] MLflow metric log failed (non-fatal): {exc}")

        # save artefacts
        save_metrics(metrics, stage, model_type)
        hm = generate_heatmap(metrics, stage)
        if hm:
            try:
                mlflow.log_artifact(str(hm))
            except Exception as exc:
                print(f"[WARN] MLflow heatmap artifact failed (non-fatal): {exc}")

        try:
            upload_experiment_artifacts(f"{stage}_refined")
        except Exception as exc:
            print(f"[WARN] Experiment artifacts upload failed (non-fatal): {exc}")

        print(f"\n[SUMMARY] Refined [{stage}]")
        print(f"  Precision : {metrics['precision']:.4f}")
        print(f"  Recall    : {metrics['recall']:.4f}")
        print(f"  mAP50     : {metrics['map50']:.4f}")
        print(f"  mAP50-95  : {metrics['map50_95']:.4f}")
        print(f"  Model     : {minio_uri}")
        print(f"  MLflow run: {mlflow.active_run().info.run_id}")

    return metrics
