"""
utils/visualization.py
Visualization utilities for experiment results and analysis.
Generates publication-quality figures for the thesis/paper.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns


# Set publication-quality style
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})


def plot_training_curves(history_path: str, output_dir: str):
    """Plot training loss and metrics over epochs."""
    with open(history_path) as f:
        history = json.load(f)

    train_data = history["train"]
    epochs = list(range(1, len(train_data) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Meta-loss
    losses = [d["meta_loss"] for d in train_data]
    axes[0].plot(epochs, losses, "b-", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Meta Loss")
    axes[0].set_title("Training Meta-Loss")
    axes[0].grid(True, alpha=0.3)

    # Dice score
    dice = [d["dice"] for d in train_data]
    axes[1].plot(epochs, dice, "g-", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_title("Training Dice Score")
    axes[1].grid(True, alpha=0.3)

    # Per-centre Dice
    centres = list(train_data[0].get("per_centre_dice", {}).keys())
    colors = plt.cm.Set2(np.linspace(0, 1, len(centres)))
    for centre, color in zip(centres, colors):
        centre_dice = [d.get("per_centre_dice", {}).get(centre, 0)
                        for d in train_data]
        axes[2].plot(epochs, centre_dice, "-", color=color,
                      label=centre, linewidth=2)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dice Score")
    axes[2].set_title("Per-Centre Training Dice")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"))
    plt.close()


def plot_comparison_table(results: dict, output_dir: str, title: str = ""):
    """
    Create a comparison bar chart across methods and centres.

    results format:
    {
        "Method A": {"Centre1": {"dice": 0.85, "iou": 0.78}, ...},
        "Method B": {"Centre1": {"dice": 0.90, "iou": 0.83}, ...},
    }
    """
    methods = list(results.keys())
    centres = list(list(results.values())[0].keys())
    x = np.arange(len(centres))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))

    for i, (method, color) in enumerate(zip(methods, colors)):
        dice_scores = [results[method][c]["dice"] for c in centres]
        offset = (i - len(methods) / 2 + 0.5) * width
        bars = ax.bar(x + offset, dice_scores, width, label=method,
                       color=color, edgecolor="white", linewidth=0.5)
        # Add value labels
        for bar, val in zip(bars, dice_scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Test Centre")
    ax.set_ylabel("Dice Score")
    ax.set_title(title or "Method Comparison Across Centres")
    ax.set_xticks(x)
    ax.set_xticklabels(centres, rotation=15, ha="right")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "method_comparison.png"))
    plt.close()


def plot_ablation_study(ablation_results: dict, output_dir: str):
    """
    Visualize ablation study results.

    ablation_results format:
    {
        "Full Model (MAML+FAW)": {"dice": 0.90, "iou": 0.84},
        "Without FAW": {"dice": 0.86, "iou": 0.79},
        "Without ASPP": {"dice": 0.87, "iou": 0.80},
        ...
    }
    """
    configs = list(ablation_results.keys())
    dice_scores = [ablation_results[c]["dice"] for c in configs]
    iou_scores = [ablation_results[c]["iou"] for c in configs]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Dice
    colors = ["#2ecc71" if i == 0 else "#95a5a6" for i in range(len(configs))]
    bars1 = axes[0].barh(configs, dice_scores, color=colors, edgecolor="white")
    axes[0].set_xlabel("Dice Score")
    axes[0].set_title("Ablation Study — Dice")
    for bar, val in zip(bars1, dice_scores):
        axes[0].text(val + 0.005, bar.get_y() + bar.get_height()/2,
                      f"{val:.4f}", va="center")

    # IoU
    bars2 = axes[1].barh(configs, iou_scores, color=colors, edgecolor="white")
    axes[1].set_xlabel("IoU Score")
    axes[1].set_title("Ablation Study — IoU")
    for bar, val in zip(bars2, iou_scores):
        axes[1].text(val + 0.005, bar.get_y() + bar.get_height()/2,
                      f"{val:.4f}", va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_study.png"))
    plt.close()


def plot_inner_lr_analysis(model, output_dir: str):
    """
    Visualize the learned per-parameter learning rates from the FAW module.
    Shows which parts of the network adapt more quickly.
    """
    if not hasattr(model, "faw") or not model.faw.learnable_lr:
        print("FAW learnable LR not available")
        return

    lrs = model.faw.get_inner_lrs()

    stages = list(lrs.keys())
    lr_values = [lrs[s].item() for s in stages]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(stages)))
    bars = ax.bar(stages, lr_values, color=colors, edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, lr_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
                 f"{val:.5f}", ha="center", va="bottom", fontsize=10)

    ax.set_xlabel("Model Stage")
    ax.set_ylabel("Learned Inner Learning Rate")
    ax.set_title("FAW: Per-Stage Adaptation Learning Rates")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "learned_inner_lrs.png"))
    plt.close()


def create_results_latex_table(results: dict) -> str:
    """
    Generate LaTeX table for thesis/paper.

    Args:
        results: {method_name: {centre: {dice, iou, precision, recall, mae}}}
    Returns:
        LaTeX table string
    """
    methods = list(results.keys())
    centres = list(list(results.values())[0].keys())
    metrics = ["dice", "iou", "precision", "recall", "mae"]

    # Table header
    header = "Method"
    for centre in centres:
        header += f" & \\multicolumn{{5}}{{c}}{{{centre}}}"
    header += " \\\\"

    subheader = ""
    for _ in centres:
        subheader += " & Dice & IoU & Prec & Rec & MAE"
    subheader += " \\\\"

    rows = []
    for method in methods:
        row = method
        for centre in centres:
            m = results[method][centre]
            row += f" & {m['dice']:.3f} & {m['iou']:.3f} & {m['precision']:.3f}"
            row += f" & {m['recall']:.3f} & {m['mae']:.4f}"
        row += " \\\\"
        rows.append(row)

    table = f"""\\begin{{table*}}[t]
\\centering
\\caption{{Multi-Centre Polyp Segmentation Results}}
\\label{{tab:results}}
\\begin{{tabular}}{{l{'|ccccc' * len(centres)}}}
\\toprule
{header}
\\midrule
{subheader}
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}"""

    return table
