from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

from .config import CLASS_NAMES, YOLO_DEVICE

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _safe_scalar(val) -> float:
    if val is None:
        return 0.0
    try:
        if isinstance(val, np.ndarray):
            if val.size == 0:
                return 0.0
            return float(val.mean()) if val.size > 1 else float(val.item())
        if hasattr(val, "numel"):
            if val.numel() == 0:
                return 0.0
            return float(val.mean().item()) if val.numel() > 1 else float(val.item())
        if isinstance(val, (list, tuple)):
            if not val:
                return 0.0
            return float(sum(val) / len(val))
        return float(val)
    except Exception:
        return 0.0


def ensure_yolo_yaml(dataset_path: Path) -> Path:
    dataset_path = Path(dataset_path)
    yaml_path = dataset_path / "data.yaml"

    if yaml_path.exists():
        with open(yaml_path) as f:
            existing = yaml.safe_load(f)
        if existing.get("names") and existing.get("nc") == len(CLASS_NAMES):
            return yaml_path

    data = {
        "path": str(dataset_path.absolute()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images" if (dataset_path / "test").exists() else "val/images",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }

    with open(yaml_path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False)

    print(f"[OK] Created data.yaml with {len(CLASS_NAMES)} classes")
    return yaml_path


def validate_dataset(dataset_path: Path) -> dict:
    dataset_path = Path(dataset_path)
    train_dir = dataset_path / "train" / "images"
    val_dir = dataset_path / "val" / "images"

    for d in (train_dir, val_dir):
        if not d.exists():
            raise FileNotFoundError(f"Missing directory: {d}")

    train_imgs = [f for f in train_dir.glob("*") if f.suffix.lower() in IMAGE_EXTS]
    val_imgs = [f for f in val_dir.glob("*") if f.suffix.lower() in IMAGE_EXTS]

    if not train_imgs:
        raise ValueError(f"No training images in {train_dir}")
    if not val_imgs:
        raise ValueError(f"No validation images in {val_dir}")

    print(f"[OK] Dataset validated: {len(train_imgs)} train, {len(val_imgs)} val")
    return {"train_count": len(train_imgs), "val_count": len(val_imgs)}


def evaluate_model(
    model: YOLO,
    dataset_path: Path,
    model_name: str,
) -> dict:
    print(f"\n[*] Evaluating {model_name}")
    dataset_path = Path(dataset_path)
    yaml_path = ensure_yolo_yaml(dataset_path)

    try:
        results = model.val(data=str(yaml_path), device=YOLO_DEVICE, verbose=False)
    except Exception as exc:
        print(f"[ERROR] Evaluation failed: {exc}")
        return {
            "name": model_name, "precision": 0.0, "recall": 0.0,
            "map50": 0.0, "map50_95": 0.0,
            "per_class_ap": {}, "class_names": {},
            "timestamp": datetime.now().isoformat(), "error": str(exc),
        }

    with open(yaml_path) as f:
        class_names = yaml.safe_load(f).get("names", {})

    per_class = {}
    if hasattr(results, "ap_class_index") and hasattr(results, "ap"):
        for idx, ap in zip(results.ap_class_index, results.ap):
            per_class[class_names.get(int(idx), f"class_{idx}")] = _safe_scalar(ap)

    box = getattr(results, "box", None)
    precision = recall = map50 = map50_95 = 0.0

    if box is not None:
        precision = _safe_scalar(getattr(box, "p", None))
        recall = _safe_scalar(getattr(box, "r", None))
        map50 = _safe_scalar(getattr(box, "map50", None))
        map50_95 = _safe_scalar(getattr(box, "map", None))

    if hasattr(results, "results_dict"):
        rd = results.results_dict
        if precision == 0.0:
            precision = float(rd.get("metrics/precision(B)", 0.0))
        if recall == 0.0:
            recall = float(rd.get("metrics/recall(B)", 0.0))
        if map50 == 0.0:
            map50 = float(rd.get("metrics/mAP50(B)", 0.0))
        if map50_95 == 0.0:
            map50_95 = float(rd.get("metrics/mAP50-95(B)", 0.0))

    return {
        "name": model_name,
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50_95": map50_95,
        "per_class_ap": per_class,
        "class_names": class_names,
        "timestamp": datetime.now().isoformat(),
    }
