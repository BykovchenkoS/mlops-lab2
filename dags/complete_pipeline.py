from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "mlops",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "start_date": datetime(2024, 1, 1),
}

dag = DAG(
    "mlops_complete_pipeline",
    default_args=default_args,
    description="Wildlife classification pipeline (YOLO + MLflow + MinIO)",
    schedule="@monthly",
    catchup=False,
    tags=["mlops", "yolo", "wildlife"],
    max_active_runs=1,
)

# =============================
# 1. DATA ACQUISITION
# =============================
download_task = BashOperator(
    task_id="download_datasets",
    bash_command="cd /workspace && uv run python source/downloading/robo_download.py",
    dag=dag,
)

merge_task = BashOperator(
    task_id="merge_datasets",
    bash_command="cd /workspace && uv run python source/preprocessing/merge_and_upload_datasets.py",
    dag=dag,
)

finalize_task = BashOperator(
    task_id="finalize_dataset",
    bash_command="cd /workspace && uv run python source/preprocessing/yolo_finalize_dataset.py",
    dag=dag,
)

# =============================
# 2. AFRICAN WILDLIFE BASELINE
#    (domain-specific pre-trained model)
# =============================
aw_baseline_task = BashOperator(
    task_id="aw_baseline",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models aw-baseline "
        "--dataset /workspace/dataset_yolo --epochs 10"
    ),
    dag=dag,
)

# =============================
# 3. BASELINE (pre-clean, COCO zero-shot)
# =============================
baseline_pre = BashOperator(
    task_id="baseline_pre_clean",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models baseline "
        "--dataset /workspace/dataset_yolo --stage pre_clean"
    ),
    dag=dag,
)

# =============================
# 4. CLEANING
# =============================
clean_task = BashOperator(
    task_id="clean_dataset",
    bash_command=(
        "cd /workspace && "
        "uv run python source/preprocessing/clean_dataset.py "
        "/workspace/dataset_yolo --execute"
    ),
    dag=dag,
)

# =============================
# 5. BASELINE (post-clean, COCO zero-shot)
# =============================
baseline_post = BashOperator(
    task_id="baseline_post_clean",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models baseline "
        "--dataset /workspace/dataset_yolo --stage post_clean"
    ),
    dag=dag,
)

compare_baselines_task = BashOperator(
    task_id="compare_baselines",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models compare-baselines"
    ),
    dag=dag,
)

# =============================
# 6. FINE-TUNING (refined)
# =============================
train_refined = BashOperator(
    task_id="train_refined",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models refined "
        "--dataset /workspace/dataset_yolo --epochs 15 --stage refined"
    ),
    dag=dag,
)

# =============================
# 7. HYPOTHESES (Lab 2)
#    Each hypothesis runs as a separate task
#    so they can be retried individually.
# =============================
run_h1 = BashOperator(
    task_id="hypothesis_h1_larger_model",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models hypotheses "
        "--dataset /workspace/dataset_yolo --single h1_larger_model"
    ),
    dag=dag,
)

run_h2 = BashOperator(
    task_id="hypothesis_h2_high_res_augment",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models hypotheses "
        "--dataset /workspace/dataset_yolo --single h2_high_res_augment"
    ),
    dag=dag,
)

run_h3 = BashOperator(
    task_id="hypothesis_h3_freeze_backbone",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models hypotheses "
        "--dataset /workspace/dataset_yolo --single h3_freeze_backbone"
    ),
    dag=dag,
)

# =============================
# 8. FINAL ANALYSIS
# =============================
compare_all_task = BashOperator(
    task_id="compare_all",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models compare-all"
    ),
    dag=dag,
)

report_task = BashOperator(
    task_id="generate_report",
    bash_command=(
        "cd /workspace && "
        "uv run python -m source.classification.yolo_models report"
    ),
    dag=dag,
)

# =============================
# DEPENDENCIES
# =============================
# Data pipeline
download_task >> merge_task >> finalize_task

# Baselines (parallel: AW baseline and COCO zero-shot)
finalize_task >> [aw_baseline_task, baseline_pre]

# Cleaning
baseline_pre >> clean_task >> baseline_post

# Compare baselines (only needs COCO baselines)
baseline_post >> compare_baselines_task

# Fine-tuning (after baselines)
compare_baselines_task >> train_refined

# Hypotheses (parallel after refined)
train_refined >> [run_h1, run_h2, run_h3]

# Final analysis (after all hypotheses)
[run_h1, run_h2, run_h3] >> compare_all_task >> report_task
