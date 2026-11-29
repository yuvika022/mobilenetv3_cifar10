"""Generate 300 DPI plots and results_summary.md from training outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXPERIMENTS: List[Tuple[str, str, str, str, str]] = [
    ("sgd_nomom", "SGD (mom=0.0)", "1e-3", "#1f77b4", "-"),
    ("sgd_mom", "SGD (mom=0.9)", "1e-3", "#2ca02c", "-"),
    ("adam", "Adam", "1e-3", "#d62728", "-"),
    ("sgd_nomom", "SGD (mom=0.0)", "1e-5", "#1f77b4", "--"),
    ("sgd_mom", "SGD (mom=0.9)", "1e-5", "#2ca02c", "--"),
    ("adam", "Adam", "1e-5", "#d62728", "--"),
]


def load_run_df(output_dir: Path, opt_key: str, lr_tag: str) -> pd.DataFrame:
    csv_path = output_dir / f"results_{opt_key}_lr{lr_tag}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV file: {csv_path}")
    return pd.read_csv(csv_path)


def plot_test_accuracy(output_dir: Path) -> Path:
    plt.figure(figsize=(10, 6))
    for opt_key, label, lr_tag, color, linestyle in EXPERIMENTS:
        df = load_run_df(output_dir, opt_key, lr_tag)
        plt.plot(
            df["epoch"],
            df["test_acc"],
            label=f"{label}, lr={lr_tag}",
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )

    plt.title("CIFAR-10 Test Accuracy vs. Epoch (Compact MobileNetV3)", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Test Accuracy (%)", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.tight_layout()

    out_path = output_dir / "test_accuracy_vs_epoch.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_loss_by_lr(output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
    lr_groups = [("1e-3", axes[0]), ("1e-5", axes[1])]

    for lr_tag, ax in lr_groups:
        for opt_key, label, exp_lr, color, _ in EXPERIMENTS:
            if exp_lr != lr_tag:
                continue
            df = load_run_df(output_dir, opt_key, lr_tag)
            ax.plot(
                df["epoch"],
                df["train_loss"],
                label=f"{label} (Train)",
                color=color,
                linestyle="-",
                linewidth=1.8,
            )
            ax.plot(
                df["epoch"],
                df["test_loss"],
                label=f"{label} (Test)",
                color=color,
                linestyle="--",
                linewidth=1.8,
                alpha=0.85,
            )
        ax.set_title(f"Training & Test Loss (lr = {lr_tag})", fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8.5, ncol=1)

    fig.suptitle(
        "Compact MobileNetV3 Loss Curves Grouped by Learning Rate",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_path = output_dir / "loss_vs_epoch_by_lr.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_accuracy_bar_chart(output_dir: Path) -> Path:
    labels = []
    best_accs = []
    final_accs = []

    for opt_key, label, lr_tag, _, _ in EXPERIMENTS:
        df = load_run_df(output_dir, opt_key, lr_tag)
        labels.append(f"{label}\nlr={lr_tag}")
        best_accs.append(float(df["test_acc"].max()))
        final_accs.append(float(df["test_acc"].iloc[-1]))

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 6))
    bars_best = ax.bar(x - width / 2, best_accs, width, label="Best Test Acc (%)", color="#2b7bba")
    bars_final = ax.bar(x + width / 2, final_accs, width, label="Final Test Acc (%)", color="#74b9ff")

    ax.set_title(
        "Best vs. Final Test Accuracy Across All 6 Configurations",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, min(100, max(best_accs) + 12))
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(fontsize=10.5)

    for bar in list(bars_best) + list(bars_final):
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    plt.tight_layout()
    out_path = output_dir / "accuracy_summary_bar.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def format_duration(seconds: float) -> str:
    mins, secs = divmod(int(round(seconds)), 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


def generate_summary_md(output_dir: Path) -> Path:
    meta_path = output_dir / "experiment_metadata.json"
    meta: Dict = {}
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)

    rows = []
    for opt_key, label, lr_tag, _, _ in EXPERIMENTS:
        df = load_run_df(output_dir, opt_key, lr_tag)
        total_time = float(df["epoch_time_sec"].sum()) if "epoch_time_sec" in df.columns else 0.0
        rows.append(
            {
                "opt_key": opt_key,
                "label": label,
                "lr": lr_tag,
                "final_train_acc": float(df["train_acc"].iloc[-1]),
                "final_test_acc": float(df["test_acc"].iloc[-1]),
                "best_test_acc": float(df["test_acc"].max()),
                "final_test_loss": float(df["test_loss"].iloc[-1]),
                "time_sec": total_time,
            }
        )

    best_overall = max(rows, key=lambda r: r["best_test_acc"])
    adam_1e3 = next(r for r in rows if r["opt_key"] == "adam" and r["lr"] == "1e-3")
    sgd_mom_1e3 = next(r for r in rows if r["opt_key"] == "sgd_mom" and r["lr"] == "1e-3")
    sgd_nomom_1e3 = next(r for r in rows if r["opt_key"] == "sgd_nomom" and r["lr"] == "1e-3")
    adam_1e5 = next(r for r in rows if r["opt_key"] == "adam" and r["lr"] == "1e-5")
    sgd_mom_1e5 = next(r for r in rows if r["opt_key"] == "sgd_mom" and r["lr"] == "1e-5")
    sgd_nomom_1e5 = next(r for r in rows if r["opt_key"] == "sgd_nomom" and r["lr"] == "1e-5")

    lines = [
        "# Compact MobileNetV3 on CIFAR-10 — Experimental Summary",
        "",
        "## 1. Experimental Setup",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        "| Architecture | Compact MobileNetV3 (Stem + 4 `bneck` blocks + Lightweight Head) |",
        "| Dataset | CIFAR-10 (50,000 training / 10,000 test, 32x32 RGB, 10 classes) |",
        f"| Epochs per Run | {meta.get('epochs', len(load_run_df(output_dir, 'adam', '1e-3')))} |",
        f"| Batch Size | {meta.get('batch_size', 128)} |",
        f"| Random Seed | {meta.get('seed', 42)} |",
        f"| Device | `{meta.get('device', 'mps')}` |",
        "| Loss Function | CrossEntropyLoss |",
        f"| Trainable Parameters | {meta.get('total_params', 'N/A'):,} |"
        if isinstance(meta.get("total_params"), int)
        else "| Trainable Parameters | N/A |",
        f"| Approximate MACs | {meta.get('total_macs', 'N/A'):,} ({meta.get('total_macs', 0) / 1e6:.3f}M MAdds) |"
        if isinstance(meta.get("total_macs"), int)
        else "| Approximate MACs | N/A |",
        "",
        "## 2. Results Comparison (All 6 Runs)",
        "",
        "| Optimizer | Learning Rate | Final Train Acc (%) | Final Test Acc (%) | Best Test Acc (%) | Final Test Loss | Training Time |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        lines.append(
            f"| {r['label']} | `{r['lr']}` | {r['final_train_acc']:.2f}% | "
            f"{r['final_test_acc']:.2f}% | **{r['best_test_acc']:.2f}%** | "
            f"{r['final_test_loss']:.4f} | {format_duration(r['time_sec'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. Analytical Observations",
            "",
            f"1. **Overall Best Configuration:** `{best_overall['label']}` at `lr={best_overall['lr']}` achieved the highest test accuracy of **{best_overall['best_test_acc']:.2f}%** (final test accuracy {best_overall['final_test_acc']:.2f}%, final test loss {best_overall['final_test_loss']:.4f}).",
            f"2. **Learning Rate (`1e-3` vs `1e-5`):** Across every optimizer, `lr=1e-3` substantially outperformed `lr=1e-5` within {meta.get('epochs', 150)} epochs. At `1e-5`, weight updates are too small for plain SGD (`{sgd_nomom_1e5['best_test_acc']:.2f}%` best test acc) and SGD with momentum (`{sgd_mom_1e5['best_test_acc']:.2f}%` best test acc) to converge from scratch. Adam at `1e-5` (`{adam_1e5['best_test_acc']:.2f}%`) still makes steady progress thanks to per-parameter adaptive step sizes, though it remains well below `1e-3` (`{adam_1e3['best_test_acc']:.2f}%`).",
            f"3. **Optimizer Dynamics (`SGD` vs `SGD + Momentum` vs `Adam`):** At `lr=1e-3`, Adam (`{adam_1e3['best_test_acc']:.2f}%`) adapts step sizes across depthwise, pointwise, and SE layers and converges rapidly. Adding momentum (`0.9`) to SGD (`{sgd_mom_1e3['best_test_acc']:.2f}%`) dramatically accelerates convergence compared to vanilla SGD without momentum (`{sgd_nomom_1e3['best_test_acc']:.2f}%`) by damping oscillations and accumulating velocity along consistent gradient directions.",
            "",
            "## 4. Generated Artifacts",
            "",
            "- `test_accuracy_vs_epoch.png` — Test accuracy comparison across all 6 runs (300 DPI)",
            "- `loss_vs_epoch_by_lr.png` — Training & test loss curves grouped by learning rate (300 DPI)",
            "- `accuracy_summary_bar.png` — Best vs. final test accuracy bar chart (300 DPI)",
        ]
    )

    summary_path = output_dir / "results_summary.md"
    summary_path.write_text("\n".join(lines) + "\n")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot results and generate results_summary.md")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory containing experiment CSVs",
    )
    args = parser.parse_args()

    p1 = plot_test_accuracy(args.output_dir)
    p2 = plot_loss_by_lr(args.output_dir)
    p3 = plot_accuracy_bar_chart(args.output_dir)
    md = generate_summary_md(args.output_dir)
    print(f"Generated:\n- {p1}\n- {p2}\n- {p3}\n- {md}")


if __name__ == "__main__":
    main()
