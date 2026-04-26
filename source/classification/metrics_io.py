import json
from pathlib import Path

import numpy as np

from .config import METRICS_DIR

def _convert(obj):
    """Recursively convert numpy/torch types to plain Python."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    return str(obj)

def save_metrics(metrics: dict, stage: str, model_type: str) -> Path:
    path = METRICS_DIR / f"{model_type}_{stage}_metrics.json"
    clean = json.loads(json.dumps(metrics, default=_convert))

    with open(path, "w") as fh:
        json.dump(clean, fh, indent=2)

    print(f"[OK] Metrics saved: {path}")
    return path


def load_metrics(model_type: str, stage: str) -> dict | None:
    path = METRICS_DIR / f"{model_type}_{stage}_metrics.json"
    if path.exists():
        with open(path) as fh:
            return json.load(fh)
    return None


def load_latest_metrics(stage: str) -> dict | None:
    for mt in ("baseline", "refined"):
        m = load_metrics(mt, stage)
        if m is not None:
            return m
    return None


def list_all_metrics() -> list[dict]:
    results = []
    for fp in sorted(METRICS_DIR.glob("*_metrics.json")):
        with open(fp) as fh:
            data = json.load(fh)
        data["_file"] = fp.name
        results.append(data)
    return results
