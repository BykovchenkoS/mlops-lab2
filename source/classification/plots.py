from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PLOTS_DIR, HEATMAPS_DIR, COMPARISONS_DIR


def generate_training_plots(results_dir: Path, stage: str) -> Path | None:
    csv_path = results_dir / "results.csv"
    if not csv_path.exists():
        print(f"[WARN] No results.csv in {results_dir}")
        return None

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Loss
    ax = axes[0, 0]
    for col, lbl in [("train/box_loss", "Train Box"),
                     ("train/cls_loss", "Train Cls"),
                     ("val/box_loss", "Val Box"),
                     ("val/cls_loss", "Val Cls")]:
        if col in df.columns:
            ax.plot(df.index, df[col], label=lbl, linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(f"Loss Curves — {stage}")
    ax.legend(); ax.grid(True, alpha=0.3)

    # mAP
    ax = axes[0, 1]
    for col, lbl, mk in [("metrics/mAP50(B)", "mAP50", "o"),
                          ("metrics/mAP50-95(B)", "mAP50-95", "s")]:
        if col in df.columns:
            ax.plot(df.index, df[col], label=lbl, linewidth=2, marker=mk)
    ax.set_xlabel("Epoch"); ax.set_ylabel("mAP")
    ax.set_title(f"mAP Curves — {stage}")
    ax.legend(); ax.grid(True, alpha=0.3)

    # Precision & Recall
    ax = axes[1, 0]
    for col, lbl, mk in [("metrics/precision(B)", "Precision", "o"),
                          ("metrics/recall(B)", "Recall", "s")]:
        if col in df.columns:
            ax.plot(df.index, df[col], label=lbl, linewidth=2, marker=mk)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
    ax.set_title(f"Precision & Recall — {stage}")
    ax.legend(); ax.grid(True, alpha=0.3)

    # Learning rate
    ax = axes[1, 1]
    if "lr/pg0" in df.columns:
        ax.plot(df.index, df["lr/pg0"], label="Learning Rate",
                linewidth=2, color="green")
    ax.set_xlabel("Epoch"); ax.set_ylabel("LR")
    ax.set_title(f"Learning Rate Schedule — {stage}")
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_yscale("log")

    plt.tight_layout()
    out = PLOTS_DIR / f"training_curves_{stage}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Training plots saved: {out}")
    return out


def generate_heatmap(metrics: dict, stage: str) -> Path | None:
    per_class = metrics.get("per_class_ap", {})
    if not per_class:
        print(f"[WARN] No class metrics for stage '{stage}'")
        return None

    HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)

    sorted_cls = sorted(per_class.items(), key=lambda x: x[1], reverse=True)
    names = [c[0][:20] for c in sorted_cls]
    vals = [c[1] for c in sorted_cls]

    fig, ax = plt.subplots(figsize=(12, max(5, len(names) * 0.4)))
    colors = plt.cm.RdYlGn(np.clip(np.array(vals), 0, 1))
    bars = ax.barh(names, vals, color=colors)
    ax.set_title(f"Per-Class Average Precision — {stage}")
    ax.set_xlabel("AP"); ax.set_xlim(0, 1.0)

    for bar, v in zip(bars, vals):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    out = HEATMAPS_DIR / f"heatmap_{stage}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Heatmap saved: {out}")
    return out


def generate_comparison_bars(
    metrics_dict: dict[str, dict],
    title: str = "Model Comparison",
    filename: str = "comparison.png",
) -> Path | None:
    if not metrics_dict:
        print("[WARN] Nothing to compare")
        return None

    COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)
    labels = ["Precision", "Recall", "mAP50", "mAP50-95"]
    keys = ["precision", "recall", "map50", "map50_95"]

    model_names = list(metrics_dict.keys())
    x = np.arange(len(labels))
    width = 0.8 / len(model_names)

    fig, ax = plt.subplots(figsize=(10 + 2 * len(model_names), 6))
    for i, name in enumerate(model_names):
        vals = [metrics_dict[name].get(k, 0) for k in keys]
        offset = (i - len(model_names) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=name)

    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc="best")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = COMPARISONS_DIR / filename
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Comparison chart saved: {out}")
    return out


def generate_confusion_summary(metrics: dict, stage: str) -> str:
    per_class = metrics.get("per_class_ap", {})
    if not per_class:
        return f"  [No per-class data for '{stage}']"

    sorted_cls = sorted(per_class.items(), key=lambda x: x[1], reverse=True)

    lines = [f"  Class ranking for '{stage}':"]
    for rank, (cls, ap) in enumerate(sorted_cls, 1):
        status = "STRONG" if ap >= 0.6 else "MEDIUM" if ap >= 0.3 else "WEAK"
        lines.append(f"    {rank}. {cls:<12} AP={ap:.4f}  [{status}]")

    return "\n".join(lines)
