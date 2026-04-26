from pathlib import Path
import mlflow
from ultralytics import YOLO

from .config import (
    YOLO_DEVICE,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_BASELINE,
    AFRICAN_WILDLIFE_YAML,
    AFRICAN_WILDLIFE_MODEL_PATH,
)
from .evaluation import validate_dataset, evaluate_model
from .metrics_io import save_metrics
from .plots import generate_heatmap, generate_training_plots
from .minio_utils import upload_model_to_minio


def run_african_wildlife_baseline(
    target_dataset_path: str | Path,
    epochs: int = 10,
    model_weights: str = "yolov8n.pt",
) -> dict:
    target_dataset_path = Path(target_dataset_path)
    stage = "african_wildlife_baseline"

    AFRICAN_WILDLIFE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"AFRICAN WILDLIFE BASELINE  epochs={epochs}")
    print(f"{'='*50}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_BASELINE)

    with mlflow.start_run(run_name=f"aw_baseline_{epochs}ep"):
        mlflow.log_params({
            "stage": stage,
            "model": model_weights,
            "epochs": epochs,
            "device": YOLO_DEVICE,
            "source_dataset": "ultralytics/african-wildlife",
            "target_dataset": str(target_dataset_path),
        })

        train_output_dir = Path("runs/detect/experiments/african_wildlife_train")
        best_aw_path = train_output_dir / "weights" / "best.pt"

        if best_aw_path.exists():
            print(f"\n[*] Found existing weights at {best_aw_path}, skipping training")
            aw_results_dir = train_output_dir
            train_results = None
        else:
            # Step 1: Train on African Wildlife
            print(f"\n[*] Step 1/3: Training on African Wildlife dataset ({epochs} epochs) ...")
            print(f"    Dataset YAML: {AFRICAN_WILDLIFE_YAML}")

            model = YOLO(model_weights)
            train_results = model.train(
                data=AFRICAN_WILDLIFE_YAML,
                epochs=epochs,
                imgsz=640,
                batch=4,
                device=YOLO_DEVICE,
                project="experiments",
                name="african_wildlife_train",
                exist_ok=True,
                verbose=True,
                patience=5,
            )
            aw_results_dir = Path(train_results.save_dir)
            best_aw_path = aw_results_dir / "weights" / "best.pt"

        # training plots (only if we trained)
        if train_results is not None:
            plot_path = generate_training_plots(aw_results_dir, "african_wildlife_train")
            if plot_path:
                try:
                    mlflow.log_artifact(str(plot_path))
                except Exception as exc:
                    print(f"[WARN] MLflow artifact log failed (non-fatal): {exc}")

        # Step 2: Save weights
        if not best_aw_path.exists():
            raise FileNotFoundError(
                f"African Wildlife training failed — {best_aw_path} not found"
            )

        # Copy to known location
        import shutil
        shutil.copy2(str(best_aw_path), str(AFRICAN_WILDLIFE_MODEL_PATH))
        print(f"[OK] Saved African Wildlife weights: {AFRICAN_WILDLIFE_MODEL_PATH}")

        # Upload to MinIO
        minio_uri = ""
        try:
            minio_uri = upload_model_to_minio(
                AFRICAN_WILDLIFE_MODEL_PATH, "african_wildlife_baseline"
            )
            mlflow.log_param("minio_model_path", minio_uri)
        except Exception as exc:
            print(f"[WARN] MinIO upload failed (non-fatal): {exc}")

        try:
            mlflow.log_artifact(str(AFRICAN_WILDLIFE_MODEL_PATH))
        except Exception as exc:
            print(f"[WARN] MLflow artifact log failed (non-fatal): {exc}")

        # Step 3: Evaluate on OUR dataset
        print(f"\n[*] Step 3/3: Evaluating on our wildlife dataset ...")
        counts = validate_dataset(target_dataset_path)

        aw_model = YOLO(str(AFRICAN_WILDLIFE_MODEL_PATH))
        metrics = evaluate_model(aw_model, target_dataset_path, stage)
        metrics["stage"] = stage
        metrics["model_type"] = "african_wildlife_baseline"
        metrics["epochs"] = epochs
        if minio_uri:
            metrics["minio_model_path"] = minio_uri

        # log metrics
        try:
            mlflow.log_metrics({
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "map50": metrics["map50"],
                "map50_95": metrics["map50_95"],
                "train_images": float(counts["train_count"]),
                "val_images": float(counts["val_count"]),
            })
            for cls, ap in metrics["per_class_ap"].items():
                mlflow.log_metric(f"ap_{cls}", ap)
        except Exception as exc:
            print(f"[WARN] MLflow metric log failed (non-fatal): {exc}")

        # save artefacts
        save_metrics(metrics, "aw_baseline", "baseline")
        hm = generate_heatmap(metrics, "aw_baseline")
        if hm:
            try:
                mlflow.log_artifact(str(hm))
            except Exception as exc:
                print(f"[WARN] MLflow heatmap artifact failed (non-fatal): {exc}")

        print(f"\n[SUMMARY] African Wildlife Baseline")
        print(f"  Precision : {metrics['precision']:.4f}")
        print(f"  Recall    : {metrics['recall']:.4f}")
        print(f"  mAP50     : {metrics['map50']:.4f}")
        print(f"  mAP50-95  : {metrics['map50_95']:.4f}")
        print(f"  Weights   : {AFRICAN_WILDLIFE_MODEL_PATH}")
        print(f"  MLflow run: {mlflow.active_run().info.run_id}")

    return metrics