"""
classification — Wildlife image classification with YOLO + MLflow + MinIO.

Sub-modules
-----------
config          Central configuration constants
minio_utils     MinIO upload / download helpers
metrics_io      Save / load experiment metrics (JSON)
evaluation      Dataset validation + model evaluation
plots           Training curves, heatmaps, comparison charts
baseline        Zero-shot pre-trained model evaluation
training        Fine-tuning loop with MLflow logging
comparisons     Compare experiments (pre/post clean, all runs)
hypotheses      Three Lab-2 hypothesis experiments
yolo_models     CLI entry point (``python -m classification …``)
"""

__all__ = [
    "run_baseline",
    "run_refined",
    "compare_baselines",
    "compare_all",
    "generate_report",
    "run_all_hypotheses",
    "run_single_hypothesis",
]
