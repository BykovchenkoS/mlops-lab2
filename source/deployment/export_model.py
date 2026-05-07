"""Экспорт лучшей модели (H3) в ONNX формат"""

import sys
from pathlib import Path

# Добавляем корень проекта в путь
WORKSPACE = Path("/workspace")
RUNS_DIR = WORKSPACE / "runs/detect/experiments"
BEST_MODEL = RUNS_DIR / "yolo_h3_freeze_backbone" / "weights" / "best.pt"
OUTPUT_DIR = WORKSPACE / "experiments" / "onnx_models"


def export_to_onnx(model_path: Path, output_dir: Path) -> Path:
    """Экспортирует YOLO модель в ONNX формат."""
    from ultralytics import YOLO

    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading model: {model_path}")
    model = YOLO(str(model_path))

    print(f"[*] Exporting to ONNX...")
    export_path = model.export(
        format="onnx",
        imgsz=640,
        opset=12,
        simplify=True,
        dynamic=False,
    )

    # Копируем в нужную папку
    import shutil
    onnx_file = Path(export_path)
    final_path = output_dir / onnx_file.name
    shutil.copy2(onnx_file, final_path)

    print(f"[OK] ONNX model saved: {final_path}")
    print(f"[OK] File size: {final_path.stat().st_size / 1024 / 1024:.1f} MB")

    return final_path


if __name__ == "__main__":
    export_to_onnx(BEST_MODEL, OUTPUT_DIR)