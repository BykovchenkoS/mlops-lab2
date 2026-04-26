from pathlib import Path

import mlflow

from .config import (
    HYPOTHESES,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_BASELINE,
    MLFLOW_EXPERIMENT_REFINED,
    MLFLOW_EXPERIMENT_HYPOTHESIS,
    MLFLOW_EXPERIMENT_COMPARISON,
    COMPARISONS_DIR,
)
from .metrics_io import load_metrics, load_latest_metrics, list_all_metrics
from .plots import generate_comparison_bars


_STAGE_LABELS = {
    "pre_clean": "COCO Zero-shot (pre-clean)",
    "post_clean": "COCO Zero-shot (post-clean)",
    "aw_baseline": "African Wildlife Baseline",
    "refined": "Refined (YOLOv8n fine-tuned)",
    "h1_larger_model": "H1: YOLOv8s larger backbone",
    "h2_high_res_augment": "H2: High-res + augmentation",
    "h3_freeze_backbone": "H3: Freeze backbone + long train",
}


def _label(m: dict) -> str:
    stage = m.get("stage", "?")
    if stage in _STAGE_LABELS:
        return _STAGE_LABELS[stage]
    model_type = m.get("model_type", "?")
    return f"{model_type} / {stage}"


def compare_baselines() -> None:
    pre = load_metrics("baseline", "pre_clean")
    post = load_metrics("baseline", "post_clean")

    if not pre:
        print("[WARN] Missing baseline_pre_clean metrics. Skipping comparison.")
        return
    if not post:
        print("[WARN] Missing baseline_post_clean metrics. Skipping comparison.")
        return

    generate_comparison_bars(
        {"Pre-clean": pre, "Post-clean": post},
        title="Baseline Comparison: Pre vs Post Clean",
        filename="baseline_compare.png",
    )
    print("[OK] Baseline comparison chart generated.")

    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_COMPARISON)
        with mlflow.start_run(run_name="baseline_comparison"):
            mlflow.log_metrics({
                "pre_clean_map50": pre.get("map50", 0),
                "post_clean_map50": post.get("map50", 0),
                "improvement": post.get("map50", 0) - pre.get("map50", 0),
            })
    except Exception as exc:
        print(f"[WARN] MLflow logging failed (non-fatal): {exc}")


def compare_all() -> None:
    all_m = list_all_metrics()
    if not all_m:
        print("[WARN] No metrics files found. Cannot generate comparison chart.")
        return

    metrics_dict = {}
    for m in all_m:
        metrics_dict[_label(m)] = m

    generate_comparison_bars(
        metrics_dict,
        title="All Experiments Comparison",
        filename="all_experiments_compare.png",
    )
    print(f"[OK] All-experiments comparison chart generated ({len(metrics_dict)} models).")

    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_COMPARISON)
        with mlflow.start_run(run_name="all_experiments_comparison"):
            for label, m in metrics_dict.items():
                safe_key = label.replace(" ", "_").replace("(", "").replace(")", "")[:50]
                mlflow.log_metrics({
                    f"{safe_key}_map50": m.get("map50", 0),
                    f"{safe_key}_precision": m.get("precision", 0),
                    f"{safe_key}_recall": m.get("recall", 0),
                })
    except Exception as exc:
        print(f"[WARN] MLflow logging failed (non-fatal): {exc}")


def _fmt_row(name: str, m: dict, width: int = 50) -> str:
    precision = m.get("precision", 0)
    recall = m.get("recall", 0)
    map50 = m.get("map50", 0)
    map5095 = m.get("map50_95", 0)
    per_class = m.get("per_class_ap", {})

    lines = [
        f"  {name}",
        f"    Precision:  {precision:.4f}    Recall:  {recall:.4f}",
        f"    mAP50:      {map50:.4f}    mAP50-95: {map5095:.4f}",
    ]

    if per_class:
        lines.append("    Per-class AP:")
        for cls, ap in sorted(per_class.items(), key=lambda x: -x[1]):
            bar_len = int(ap * 30)
            bar = "#" * bar_len + "-" * (30 - bar_len)
            lines.append(f"      {cls:<12} {ap:.4f}  [{bar}]")
    return "\n".join(lines)


def _section(title: str, width: int = 70) -> str:
    return f"\n{'=' * width}\n  {title}\n{'=' * width}"


def generate_report() -> str:
    all_m = list_all_metrics()

    if not all_m:
        report = "[WARN] No experiment results found."
        print(report)
        return report

    priority = {"baseline": 0, "refined": 1, "hypothesis": 2, "african_wildlife_baseline": 0}
    all_m.sort(key=lambda m: (priority.get(m.get("model_type", ""), 99), m.get("stage", "")))

    lines = []

    lines.append(_section("WILDLIFE CLASSIFICATION - LABORATORY 2 EXPERIMENT REPORT"))
    lines.append("")

    lines.append(_section("1. SUMMARY TABLE"))
    lines.append("")
    lines.append(f"  {'Experiment':<45} {'Prec':>6} {'Rec':>6} {'mAP50':>7} {'mAP50-95':>9}")
    lines.append(f"  {'-'*75}")

    for m in all_m:
        name = _label(m)
        p = m.get("precision", 0)
        r = m.get("recall", 0)
        m50 = m.get("map50", 0)
        m5095 = m.get("map50_95", 0)
        lines.append(f"  {name:<45} {p:>6.4f} {r:>6.4f} {m50:>7.4f} {m5095:>9.4f}")

    lines.append("")

    lines.append(_section("2. DETAILED METRICS"))
    lines.append("")

    for m in all_m:
        name = _label(m)
        lines.append(f"--- {name} ---")
        lines.append(f"  Timestamp : {m.get('timestamp', 'N/A')}")
        lines.append(f"  Model type: {m.get('model_type', 'N/A')}")
        lines.append(f"  Epochs    : {m.get('epochs', 'N/A')}")
        lines.append(_fmt_row(name, m))
        lines.append("")

    best = max(all_m, key=lambda m: m.get("map50", 0))
    best_label = _label(best)
    best_map50 = best.get("map50", 0)

    lines.append(_section("3. BEST MODEL"))
    lines.append(f"  {best_label}")
    lines.append(f"  mAP50 = {best_map50:.4f}")
    lines.append("")

    lines.append(_section("4. HYPOTHESIS ANALYSIS (Lab 2)"))
    lines.append("")

    hyp_results = [m for m in all_m if m.get("model_type") == "hypothesis"]
    refined_results = [m for m in all_m if m.get("model_type") == "refined"]
    baseline_results = [m for m in all_m if m.get("model_type") == "baseline"]
    aw_results = [m for m in all_m if m.get("stage") == "aw_baseline"]

    if hyp_results:
        ref_map50 = refined_results[0].get("map50", 0) if refined_results else 0.0
        base_map50 = baseline_results[0].get("map50", 0) if baseline_results else 0.0

        lines.append(f"  Reference points:")
        lines.append(f"    COCO zero-shot baseline mAP50 : {base_map50:.4f}")
        if aw_results:
            lines.append(f"    African Wildlife baseline mAP50: {aw_results[0].get('map50', 0):.4f}")
        lines.append(f"    Refined model mAP50            : {ref_map50:.4f}")
        lines.append("")

        lines.append(f"  {'Hypothesis':<50} {'mAP50':>7} {'Delta':>8} {'Verdict'}")
        lines.append(f"  {'-'*80}")

        best_hyp = None
        best_hyp_map50 = -1

        for m in hyp_results:
            stage = m.get("stage", "?")
            cfg = HYPOTHESES.get(stage, {})
            hyp_name = cfg.get("name", stage)
            hyp_desc = cfg.get("description", "No description")

            map50 = m.get("map50", 0)
            delta = map50 - ref_map50

            if map50 > best_hyp_map50:
                best_hyp = stage
                best_hyp_map50 = map50

            if delta > 0.01:
                verdict = "IMPROVED (+)"
            elif delta < -0.01:
                verdict = "WORSE (-)"
            else:
                verdict = "SIMILAR (~)"

            lines.append(f"  {hyp_name:<50} {map50:>7.4f} {delta:>+8.4f}  {verdict}")
            lines.append(f"    {hyp_desc}")
            lines.append("")

        lines.append(f"  Conclusion:")
        if best_hyp and best_hyp_map50 > ref_map50:
            best_cfg = HYPOTHESES.get(best_hyp, {})
            lines.append(f"    Best hypothesis: {best_cfg.get('name', best_hyp)}")
            lines.append(f"    Improvement over refined: +{best_hyp_map50 - ref_map50:.4f} mAP50")
            lines.append(
                f"    The '{best_cfg.get('name', best_hyp)}' approach yielded the best results. "
                f"This suggests that {best_cfg.get('description', 'this strategy')}."
            )
        else:
            lines.append(
                "    No hypothesis significantly outperformed the refined baseline. "
                "This could indicate that the dataset is too small for larger models to "
                "show their advantage, or that the base hyperparameters are already "
                "near-optimal for this task."
            )
        lines.append("")

        lines.append(f"  Per-class improvement analysis (best hypothesis vs refined):")
        if refined_results and hyp_results:
            ref_per_class = refined_results[0].get("per_class_ap", {})

            best_hyp_m = max(hyp_results, key=lambda m: m.get("map50", 0))
            hyp_per_class = best_hyp_m.get("per_class_ap", {})

            all_classes = sorted(set(list(ref_per_class.keys()) + list(hyp_per_class.keys())))
            lines.append(f"    {'Class':<15} {'Refined':>10} {'Best Hyp':>10} {'Delta':>10}")
            lines.append(f"    {'-'*47}")
            for cls in all_classes:
                ref_ap = ref_per_class.get(cls, 0)
                hyp_ap = hyp_per_class.get(cls, 0)
                d = hyp_ap - ref_ap
                lines.append(f"    {cls:<15} {ref_ap:>10.4f} {hyp_ap:>10.4f} {d:>+10.4f}")
        lines.append("")
    else:
        lines.append("  No hypothesis experiments found.")
        lines.append("")

    lines.append(_section("5. WEAK CLASS ANALYSIS"))
    lines.append("")

    class_aps = {}
    for m in all_m:
        for cls, ap in m.get("per_class_ap", {}).items():
            if cls not in class_aps:
                class_aps[cls] = []
            class_aps[cls].append(ap)

    if class_aps:
        lines.append(f"  {'Class':<15} {'Best AP':>10} {'Avg AP':>10} {'Worst AP':>10} {'Status'}")
        lines.append(f"  {'-'*60}")

        weak_classes = []
        for cls in sorted(class_aps.keys()):
            aps = class_aps[cls]
            best_ap = max(aps)
            avg_ap = sum(aps) / len(aps)
            worst_ap = min(aps)

            if avg_ap < 0.3:
                status = "WEAK"
                weak_classes.append(cls)
            elif avg_ap < 0.6:
                status = "MEDIUM"
            else:
                status = "STRONG"

            lines.append(f"  {cls:<15} {best_ap:>10.4f} {avg_ap:>10.4f} {worst_ap:>10.4f}  {status}")

        if weak_classes:
            lines.append("")
            lines.append(f"  Weak classes detected: {', '.join(weak_classes)}")
            lines.append(
                "  Recommendation: collect more training data for these classes, "
                "or use class-weighted loss / oversampling to improve detection."
            )
        else:
            lines.append("")
            lines.append("  All classes show reasonable performance across experiments.")
        lines.append("")

    lines.append(_section("END OF REPORT"))

    report = "\n".join(lines)
    print(report)

    COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = COMPARISONS_DIR / "experiment_report.txt"
    report_path.write_text(report)
    print(f"\n[OK] Report saved: {report_path}")

    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_COMPARISON)
        with mlflow.start_run(run_name="final_report"):
            mlflow.log_metric("best_map50", best_map50)
            mlflow.log_artifact(str(report_path))
    except Exception as exc:
        print(f"[WARN] MLflow logging failed (non-fatal): {exc}")

    return report
