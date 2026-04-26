import os
import sys
from pathlib import Path

# ===========================
# Paths (inside the container)
# ===========================
PROJECT_ROOT = Path("/workspace")
DATASET_DIR = PROJECT_ROOT / "dataset_yolo"
STAGING_DIR = PROJECT_ROOT / "datasets_staging"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
METRICS_DIR = EXPERIMENTS_DIR / "metrics"
PLOTS_DIR = EXPERIMENTS_DIR / "plots"
HEATMAPS_DIR = EXPERIMENTS_DIR / "heatmaps"
COMPARISONS_DIR = EXPERIMENTS_DIR / "comparisons"

# Ensure directories exist
for _d in [METRICS_DIR, PLOTS_DIR, HEATMAPS_DIR, COMPARISONS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ===========================
# Device selection
# ===========================
YOLO_DEVICE = os.environ.get("YOLO_DEVICE", "mps" if sys.platform == "darwin" else "cpu")

# ===========================
# Model defaults
# ===========================
DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_EPOCHS = 15
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 4
DEFAULT_PATIENCE = 5

# ===========================
# Classes
# ===========================
CLASS_NAMES = ["Bear", "Boar", "Deer", "Elephant", "Tapir", "Tiger"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# ===========================
# MinIO / S3
# ===========================
MINIO_URL = os.environ.get("MINIO_URL", "minio:9000")
MINIO_USER = os.environ.get("MINIO_USER", "minioadmin")
MINIO_PASSWORD = os.environ.get("MINIO_PASSWORD", "minioadmin")
MINIO_SECURE = False

BUCKET_DATASETS = "datasets"
BUCKET_PROCESSED = "processed-datasets"
BUCKET_MODELS = "models"
BUCKET_EXPERIMENTS = "experiments"

os.environ["MLFLOW_S3_ENDPOINT_URL"] = f"http://{MINIO_URL}"
os.environ["AWS_ACCESS_KEY_ID"] = MINIO_USER
os.environ["AWS_SECRET_ACCESS_KEY"] = MINIO_PASSWORD

# ===========================
# African Wildlife baseline (Ultralytics)
# ===========================
AFRICAN_WILDLIFE_YAML = (
    "https://raw.githubusercontent.com/ultralytics/ultralytics/main/"
    "ultralytics/cfg/datasets/african-wildlife.yaml"
)
AFRICAN_WILDLIFE_MODEL_PATH = PROJECT_ROOT / "pretrained_weights" / "african_wildlife_best.pt"

# ===========================
# MLflow
# ===========================
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", "http://mlflow-server:5001"
)
MLFLOW_EXPERIMENT_BASELINE = "wildlife-yolo-baseline"
MLFLOW_EXPERIMENT_REFINED = "wildlife-yolo-refined"
MLFLOW_EXPERIMENT_HYPOTHESIS = "wildlife-yolo-hypotheses"
MLFLOW_EXPERIMENT_COMPARISON = "wildlife-yolo-comparisons"

# ===========================
# Hypotheses for Lab 2
# ===========================
HYPOTHESES = {
    "h1_larger_model": {
        "name": "H1: Larger backbone (YOLOv8s)",
        "description": (
            "Replace YOLOv8n (3.2M params) with YOLOv8s (11.2M params). "
            "A larger model has more capacity to learn fine-grained features, "
            "which should improve per-class AP, especially for under-represented classes."
        ),
        "model": "yolov8s.pt",
        "epochs": 15,
        "imgsz": 640,
        "batch": 2,
    },
    "h2_high_res_augment": {
        "name": "H2: Aggressive augmentation",
        "description": (
            "Enable strong built-in YOLO augmentations (mosaic, mixup, hsv shifts). "
            "Augmentations reduce overfitting on the small dataset. "
            "Resolution kept at 640 (1280 caused OOM on CPU)."
        ),
        "model": "yolov8n.pt",
        "epochs": 15,
        "imgsz": 640,
        "batch": 4,
        "extra_augment": True,
    },
    "h3_freeze_backbone": {
        "name": "H3: Freeze backbone + longer training",
        "description": (
            "Freeze the first 10 layers of the backbone and train only the "
            "head for 30 epochs with a lower learning rate (lr0=0.001). "
            "This leverages COCO pre-trained features and avoids catastrophic "
            "forgetting given our small dataset size."
        ),
        "model": "yolov8n.pt",
        "epochs": 30,
        "imgsz": 640,
        "batch": 4,
        "freeze": 10,
        "lr0": 0.001,
    },
}