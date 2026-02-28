"""
evaluate.py
Comprehensive evaluation script for Meta-Learning Polyp Segmentation.

Supports:
1. Standard evaluation on test sets
2. Leave-One-Centre-Out (LOCO) evaluation
3. Few-shot adaptation experiments
4. Adaptation curve analysis
5. Qualitative visualization

Usage:
    python evaluate.py --checkpoint outputs/best_model.pth --mode full
    python evaluate.py --checkpoint outputs/best_model.pth --mode few_shot --k 5
    python evaluate.py --checkpoint outputs/best_model.pth --mode loco
"""

import os
import argparse
import json
import random
import numpy as np
import yaml
from pathlib import Path

import torch
import torch.nn.functional as F
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.datasets import MultiCentrePolypDataset
from data.transforms import get_val_transforms
from models.meta_seg_model import build_model
from meta_learning.maml import MAML
from utils.metrics import compute_metrics, MetricTracker


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model_and_config(checkpoint_path, device):
    """Load model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]

    model = build_model(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, config, ckpt


def evaluate_standard(model, maml, dataset, config, output_dir):
    """Standard evaluation with adaptation on each test centre."""
    print("\n" + "=" * 60)
    print("STANDARD EVALUATION WITH ADAPTATION")
    print("=" * 60)

    results = {}
    for centre in dataset.centre_names:
        print(f"\nEvaluating: {centre}")
        tracker = MetricTracker()
        num_episodes = 10

        for ep in range(num_episodes):
            support, query, _ = dataset.sample_task(
                centre_name=centre,
                support_size=config["meta_learning"]["support_size"],
                query_size=config["meta_learning"]["query_size"]
            )

            eval_result = maml.adapt_and_evaluate(
                support["image"], support["mask"],
                query["image"], query["mask"],
                num_steps=config["meta_learning"]["inner_steps"]
            )
            tracker.update(eval_result["final_metrics"])

        metrics = tracker.compute()
        results[centre] = metrics
        print(f"  Dice: {metrics['dice']:.4f} | IoU: {metrics['iou']:.4f} | "
              f"Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")

    # Save results
    with open(os.path.join(output_dir, "standard_eval.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def evaluate_few_shot(model, maml, dataset, config, output_dir, k_values=None):
    """
    Few-shot adaptation experiment.
    Tests how quickly the model adapts with k support samples.
    """
    if k_values is None:
        k_values = config["evaluation"]["few_shot_k"]

    print("\n" + "=" * 60)
    print("FEW-SHOT ADAPTATION EXPERIMENT")
    print("=" * 60)

    results = {}
    for centre in dataset.centre_names:
        print(f"\nCentre: {centre}")
        centre_results = {}

        for k in k_values:
            tracker = MetricTracker()
            num_episodes = 10

            for ep in range(num_episodes):
                support, query, _ = dataset.sample_task(
                    centre_name=centre,
                    support_size=k,
                    query_size=config["meta_learning"]["query_size"]
                )

                eval_result = maml.adapt_and_evaluate(
                    support["image"], support["mask"],
                    query["image"], query["mask"],
                    num_steps=config["meta_learning"]["inner_steps"]
                )
                tracker.update(eval_result["final_metrics"])

            metrics = tracker.compute()
            centre_results[f"k={k}"] = metrics
            print(f"  k={k:3d}: Dice {metrics['dice']:.4f} | IoU {metrics['iou']:.4f}")

        results[centre] = centre_results

    # Plot few-shot curves
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    for centre in results:
        k_vals = k_values
        dice_vals = [results[centre][f"k={k}"]["dice"] for k in k_vals]
        ax.plot(k_vals, dice_vals, "o-", label=centre, linewidth=2, markersize=8)

    ax.set_xlabel("Number of Support Samples (k)", fontsize=14)
    ax.set_ylabel("Dice Score", fontsize=14)
    ax.set_title("Few-Shot Adaptation Performance", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(k_values)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "few_shot_curves.png"), dpi=150)
    plt.close()

    with open(os.path.join(output_dir, "few_shot_eval.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def evaluate_adaptation_curves(model, maml, dataset, config, output_dir):
    """
    Analyze how performance improves with each inner-loop adaptation step.
    This demonstrates the value of fast adaptation.
    """
    print("\n" + "=" * 60)
    print("ADAPTATION CURVE ANALYSIS")
    print("=" * 60)

    max_steps = 10
    results = {}

    for centre in dataset.centre_names:
        print(f"\nCentre: {centre}")
        step_dice = [[] for _ in range(max_steps + 1)]  # +1 for 0-shot

        for ep in range(10):
            support, query, _ = dataset.sample_task(
                centre_name=centre,
                support_size=config["meta_learning"]["support_size"],
                query_size=config["meta_learning"]["query_size"]
            )

            eval_result = maml.adapt_and_evaluate(
                support["image"], support["mask"],
                query["image"], query["mask"],
                num_steps=max_steps
            )

            for step_idx, metrics in enumerate(eval_result["step_metrics"]):
                step_dice[step_idx].append(metrics["dice"])

        # Average across episodes
        avg_curve = [np.mean(step_dice[i]) for i in range(max_steps + 1)]
        std_curve = [np.std(step_dice[i]) for i in range(max_steps + 1)]
        results[centre] = {"mean": avg_curve, "std": std_curve}

        print(f"  0-shot: {avg_curve[0]:.4f} → {max_steps}-shot: {avg_curve[-1]:.4f} "
              f"(Δ = +{avg_curve[-1] - avg_curve[0]:.4f})")

    # Plot adaptation curves
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    steps = list(range(max_steps + 1))

    for centre, data in results.items():
        mean = data["mean"]
        std = data["std"]
        ax.plot(steps, mean, "o-", label=centre, linewidth=2, markersize=6)
        ax.fill_between(steps,
                         [m - s for m, s in zip(mean, std)],
                         [m + s for m, s in zip(mean, std)],
                         alpha=0.15)

    ax.set_xlabel("Adaptation Steps", fontsize=14)
    ax.set_ylabel("Dice Score", fontsize=14)
    ax.set_title("Adaptation Curves per Centre", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "adaptation_curves.png"), dpi=150)
    plt.close()

    with open(os.path.join(output_dir, "adaptation_curves.json"), "w") as f:
        json.dump(results, f, indent=2, default=lambda x: x.tolist()
                   if isinstance(x, np.ndarray) else x)

    return results


def visualize_predictions(model, maml, dataset, config, output_dir, num_samples=5):
    """
    Generate qualitative visualization of predictions.
    Shows: Input | Ground Truth | Before Adaptation | After Adaptation
    """
    print("\n" + "=" * 60)
    print("GENERATING PREDICTION VISUALIZATIONS")
    print("=" * 60)

    vis_dir = os.path.join(output_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)
    device = next(model.parameters()).device

    for centre in dataset.centre_names:
        print(f"  Visualizing: {centre}")

        support, query, _ = dataset.sample_task(
            centre_name=centre,
            support_size=config["meta_learning"]["support_size"],
            query_size=num_samples
        )

        images = query["image"].to(device)
        masks = query["mask"].to(device)

        # Before adaptation
        model.eval()
        with torch.no_grad():
            before_outputs = model(images, deep_supervision=False)
            before_preds = torch.sigmoid(before_outputs["pred"])

        # After adaptation
        eval_result = maml.adapt_and_evaluate(
            support["image"], support["mask"],
            images, masks,
            num_steps=config["meta_learning"]["inner_steps"]
        )

        # Get adapted predictions (need to re-run after adaptation)
        adapted_params, _ = maml.inner_loop(
            support["image"].to(device),
            support["mask"].to(device)
        )

        original_params = {}
        for name, param in model.named_parameters():
            if name in adapted_params:
                original_params[name] = param.data.clone()
                param.data = adapted_params[name].data

        with torch.no_grad():
            after_outputs = model(images, deep_supervision=False)
            after_preds = torch.sigmoid(after_outputs["pred"])

        # Restore
        for name, param in model.named_parameters():
            if name in original_params:
                param.data = original_params[name]

        # Plot
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)

        for i in range(min(num_samples, images.shape[0])):
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))

            # Denormalize image
            img = images[i] * std + mean
            img = img.clamp(0, 1).cpu().permute(1, 2, 0).numpy()

            gt = masks[i, 0].cpu().numpy()
            before = before_preds[i, 0].cpu().numpy()
            after = after_preds[i, 0].cpu().numpy()

            axes[0].imshow(img)
            axes[0].set_title("Input Image", fontsize=14)

            axes[1].imshow(gt, cmap="gray")
            axes[1].set_title("Ground Truth", fontsize=14)

            axes[2].imshow(before, cmap="RdYlGn")
            dice_before = eval_result["step_metrics"][0]["dice"]
            axes[2].set_title(f"Before Adapt (Dice: {dice_before:.3f})", fontsize=14)

            axes[3].imshow(after, cmap="RdYlGn")
            dice_after = eval_result["final_metrics"]["dice"]
            axes[3].set_title(f"After Adapt (Dice: {dice_after:.3f})", fontsize=14)

            for ax in axes:
                ax.axis("off")

            plt.suptitle(f"Centre: {centre} — Sample {i+1}", fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, f"{centre}_sample{i+1}.png"),
                         dpi=150, bbox_inches="tight")
            plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate Meta-Learning Polyp Segmentation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "standard", "few_shot", "adaptation", "visualize"])
    parser.add_argument("--k", type=int, nargs="+", default=None,
                        help="Few-shot k values")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model, config, ckpt = load_model_and_config(args.checkpoint, device)
    print(f"Loaded model from epoch {ckpt.get('epoch', 'N/A')}, "
          f"best Dice: {ckpt.get('best_dice', 'N/A')}")

    # Setup MAML
    meta_cfg = config["meta_learning"]
    maml = MAML(
        model=model,
        inner_lr=meta_cfg["inner_lr"],
        inner_steps=meta_cfg["inner_steps"],
        first_order=True,  # Use first-order for evaluation speed
        use_faw=config["model"]["use_faw"]
    )

    # Load test dataset
    data_cfg = config["data"]
    test_configs = [c for c in data_cfg["centres"]
                    if c["name"] in data_cfg["test_centres"]]
    test_dataset = MultiCentrePolypDataset(
        root_dir=data_cfg["root_dir"],
        centre_configs=test_configs,
        split="test",
        image_size=data_cfg["image_size"],
        train_ratio=1.0
    )

    # Output directory
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(args.checkpoint), "evaluation"
    )
    os.makedirs(output_dir, exist_ok=True)

    # Run evaluations
    if args.mode in ["full", "standard"]:
        evaluate_standard(model, maml, test_dataset, config, output_dir)

    if args.mode in ["full", "few_shot"]:
        k_values = args.k or config["evaluation"]["few_shot_k"]
        evaluate_few_shot(model, maml, test_dataset, config, output_dir, k_values)

    if args.mode in ["full", "adaptation"]:
        evaluate_adaptation_curves(model, maml, test_dataset, config, output_dir)

    if args.mode in ["full", "visualize"]:
        visualize_predictions(model, maml, test_dataset, config, output_dir)

    print(f"\nAll results saved to: {output_dir}")


if __name__ == "__main__":
    main()
