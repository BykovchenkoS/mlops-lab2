import argparse
from pathlib import Path

from .config import DEFAULT_EPOCHS
from .minio_utils import download_dataset_from_minio
from .metrics_io import load_latest_metrics
from .plots import generate_heatmap

from .baseline import run_baseline
from .african_wildlife_baseline import run_african_wildlife_baseline
from .training import run_refined
from .comparisons import compare_baselines, compare_all, generate_report
from .hypotheses import run_all_hypotheses, run_single_hypothesis


def _resolve_dataset(args) -> Path:
    if args.dataset:
        return Path(args.dataset)
    return download_dataset_from_minio()


def main():
    parser = argparse.ArgumentParser(
        description="YOLO Wildlife Classification Pipeline (MLflow + MinIO)"
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # baseline
    p = sub.add_parser("baseline", help="Evaluate pre-trained model (no training)")
    p.add_argument("--dataset", default=None)
    p.add_argument("--stage", default="pre_clean")

    # refined
    p = sub.add_parser("refined", help="Fine-tune model on dataset")
    p.add_argument("--dataset", default=None)
    p.add_argument("--stage", default="refined")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--model", default="yolov8n.pt", help="Model weights file")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--freeze", type=int, default=0)
    p.add_argument("--lr0", type=float, default=0.01)

    # hypotheses
    p = sub.add_parser("hypotheses", help="Run all Lab-2 hypothesis experiments")
    p.add_argument("--dataset", default=None)
    p.add_argument("--single", default=None,
                   help="Run only one hypothesis by ID (e.g. h1_larger_model)")

    # aw-baseline
    p = sub.add_parser("aw-baseline",
                       help="Train on African Wildlife dataset as domain baseline")
    p.add_argument("--dataset", default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--model", default="yolov8n.pt")

    # heatmap
    p = sub.add_parser("heatmap", help="Regenerate heatmap from saved metrics")
    p.add_argument("--stage", default="refined")

    # compare-baselines
    sub.add_parser("compare-baselines",
                   help="Bar chart: pre-clean vs post-clean baseline")

    # compare-all
    sub.add_parser("compare-all",
                   help="Bar chart: all experiments (baseline + refined + hypotheses)")

    # report
    sub.add_parser("report", help="Generate text report of all experiments")

    # validate
    p = sub.add_parser("validate", help="Validate dataset structure")
    p.add_argument("--dataset", default=None)

    # download
    sub.add_parser("download", help="Download dataset from MinIO")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    DATASET_COMMANDS = {"download", "validate", "baseline", "refined", "hypotheses", "aw-baseline"}

    if args.command in DATASET_COMMANDS:
        dataset_path = _resolve_dataset(args)
        print(f"\n[INFO] Dataset : {dataset_path}")
    else:
        dataset_path = None

    # dataset-dependent commands
    if args.command == "download":
        pass  # already resolved above

    elif args.command == "validate":
        from .evaluation import validate_dataset
        validate_dataset(dataset_path)

    elif args.command == "baseline":
        run_baseline(dataset_path, args.stage)

    elif args.command == "refined":
        run_refined(
            dataset_path,
            epochs=args.epochs,
            stage=args.stage,
            model_weights=args.model,
            imgsz=args.imgsz,
            batch=args.batch,
            freeze=args.freeze,
            lr0=args.lr0,
        )

    elif args.command == "hypotheses":
        if args.single:
            run_single_hypothesis(dataset_path, args.single)
        else:
            run_all_hypotheses(dataset_path)

    # aw-baseline
    elif args.command == "aw-baseline":
        run_african_wildlife_baseline(
            dataset_path,
            epochs=args.epochs,
            model_weights=args.model,
        )

    # commands that do NOT need a dataset
    elif args.command == "heatmap":
        m = load_latest_metrics(args.stage)
        if m:
            generate_heatmap(m, args.stage)
        else:
            print(f"[ERROR] No metrics found for stage '{args.stage}'")

    elif args.command == "compare-baselines":
        compare_baselines()

    elif args.command == "compare-all":
        compare_all()

    elif args.command == "report":
        generate_report()


if __name__ == "__main__":
    main()
