from pathlib import Path

from .config import HYPOTHESES, MLFLOW_EXPERIMENT_HYPOTHESIS
from .training import run_refined


def run_all_hypotheses(dataset_path: str | Path) -> dict[str, dict]:
    dataset_path = Path(dataset_path)
    results = {}

    for hyp_id, hyp_cfg in HYPOTHESES.items():
        print(f"\n{'#'*60}")
        print(f"  {hyp_cfg['name']}")
        print(f"  {hyp_cfg['description']}")
        print(f"{'#'*60}\n")

        metrics = run_refined(
            dataset_path=dataset_path,
            epochs=hyp_cfg["epochs"],
            stage=hyp_id,
            model_weights=hyp_cfg["model"],
            imgsz=hyp_cfg["imgsz"],
            batch=hyp_cfg.get("batch", 16),
            patience=10,
            freeze=hyp_cfg.get("freeze", 0),
            lr0=hyp_cfg.get("lr0", 0.01),
            extra_augment=hyp_cfg.get("extra_augment", False),
            experiment_name=MLFLOW_EXPERIMENT_HYPOTHESIS,
            model_type="hypothesis",
        )
        results[hyp_id] = metrics

    return results


def run_single_hypothesis(
    dataset_path: str | Path,
    hypothesis_id: str,
) -> dict:
    if hypothesis_id not in HYPOTHESES:
        raise KeyError(
            f"Unknown hypothesis '{hypothesis_id}'. "
            f"Available: {list(HYPOTHESES.keys())}"
        )

    cfg = HYPOTHESES[hypothesis_id]
    return run_refined(
        dataset_path=Path(dataset_path),
        epochs=cfg["epochs"],
        stage=hypothesis_id,
        model_weights=cfg["model"],
        imgsz=cfg["imgsz"],
        batch=cfg.get("batch", 16),
        patience=10,
        freeze=cfg.get("freeze", 0),
        lr0=cfg.get("lr0", 0.01),
        extra_augment=cfg.get("extra_augment", False),
        experiment_name=MLFLOW_EXPERIMENT_HYPOTHESIS,
        model_type="hypothesis",
    )
