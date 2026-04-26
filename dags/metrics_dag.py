from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "start_date": datetime(2024, 1, 1),
}

dag = DAG(
    "metrics_and_plots",
    default_args=default_args,
    description="Generate metric plots and comparison charts",
    schedule=None,
    catchup=False,
    tags=["mlops", "metrics", "plots"],
)

heatmap_all = BashOperator(
    task_id="heatmap_all_stages",
    bash_command=(
        "cd /workspace && "
        "for stage in pre_clean post_clean aw_baseline refined "
        "h1_larger_model h2_high_res_augment h3_freeze_backbone; do "
        '  echo "--- Heatmap: $stage ---"; '
        "  metrics_file=$(ls experiments/metrics/*_${stage}_metrics.json 2>/dev/null || true); "
        '  if [ -n "$metrics_file" ]; then '
        "    uv run python -m source.classification.yolo_models heatmap "
        "--stage $stage; "
        "  else "
        '    echo "[SKIP] No metrics for stage: $stage"; '
        "  fi; "
        "done"
    ),
    dag=dag,
)

# ==========================================
# Baseline comparison (pre vs post clean)
# ==========================================
compare_baselines = BashOperator(
    task_id="compare_baselines",
    bash_command=(
        "cd /workspace && "
        'if [ -f experiments/metrics/baseline_pre_clean_metrics.json ] && '
        '   [ -f experiments/metrics/baseline_post_clean_metrics.json ]; then '
        "  uv run python -m source.classification.yolo_models compare-baselines; "
        "else "
        '  echo "[SKIP] Missing baseline metrics (need pre_clean AND post_clean)"; '
        "fi"
    ),
    dag=dag,
)

# ==========================================
# Full comparison of all experiments
# ==========================================
compare_all = BashOperator(
    task_id="compare_all_experiments",
    bash_command=(
        "cd /workspace && "
        'if ls experiments/metrics/*_metrics.json >/dev/null 2>&1; then '
        "  uv run python -m source.classification.yolo_models compare-all; "
        "else "
        '  echo "[SKIP] No metrics files found in experiments/metrics/"; '
        "fi"
    ),
    dag=dag,
)

# ==========================================
# Generate text report
# ==========================================
report = BashOperator(
    task_id="generate_report",
    bash_command=(
        "cd /workspace && "
        'if ls experiments/metrics/*_metrics.json >/dev/null 2>&1; then '
        "  uv run python -m source.classification.yolo_models report; "
        "else "
        '  echo "[SKIP] No metrics files found — cannot generate report"; '
        "fi"
    ),
    dag=dag,
)

heatmap_all >> [compare_baselines, compare_all]
compare_all >> report
