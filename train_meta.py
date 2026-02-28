"""
train_meta.py
Meta-Learning Training for Polyp Segmentation with MAML + FAW.

This is the MAIN TRAINING SCRIPT for the proposed method.

Usage:
    python train_meta.py --config configs/config.yaml
    python train_meta.py --config configs/config.yaml --loco CVC-300

Leave-One-Centre-Out (LOCO):
    For each test centre, train on all other centres and evaluate
    generalization to the held-out centre.
"""

import os
import sys
import argparse
import random
import time
import json
import numpy as np
import yaml
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from data.datasets import MultiCentrePolypDataset
from models.meta_seg_model import MetaPolypSegModel, build_model
from meta_learning.maml import MAML
from losses.seg_losses import CombinedSegLoss
from utils.metrics import compute_metrics, MetricTracker


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def create_scheduler(optimizer, config):
    """Create learning rate scheduler with warmup."""
    train_cfg = config["training"]
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=train_cfg["warmup_epochs"])
    cosine = CosineAnnealingLR(optimizer, T_max=train_cfg["scheduler_T_max"])
    return SequentialLR(optimizer, [warmup, cosine],
                         milestones=[train_cfg["warmup_epochs"]])


def train_meta_epoch(
    maml: MAML,
    dataset: MultiCentrePolypDataset,
    optimizer: torch.optim.Optimizer,
    config: dict,
    epoch: int
) -> dict:
    """
    Train one epoch using meta-learning.

    Each 'step' samples a meta-batch of tasks (one per centre),
    performs inner-loop adaptation, and updates via the outer loop.
    """
    meta_cfg = config["meta_learning"]
    maml.model.train()

    epoch_losses = []
    epoch_metrics = {"dice": [], "iou": []}
    per_centre_dice = {}

    # Number of meta-steps per epoch
    # (approximate: total images / meta_batch_size / support_size)
    total_images = sum(len(d) for d in dataset.centre_datasets.values())
    steps_per_epoch = max(
        total_images // (meta_cfg["meta_batch_size"] * meta_cfg["support_size"]),
        50
    )

    for step in range(steps_per_epoch):
        # Sample meta-batch of tasks
        tasks = dataset.sample_meta_batch(
            meta_batch_size=meta_cfg["meta_batch_size"],
            support_size=meta_cfg["support_size"],
            query_size=meta_cfg["query_size"]
        )

        # Meta-learning step
        result = maml.meta_step(tasks, optimizer)

        epoch_losses.append(result["meta_loss"])
        epoch_metrics["dice"].append(result["metrics"]["dice"])
        epoch_metrics["iou"].append(result["metrics"]["iou"])

        # Track per-centre performance
        for m in result["per_centre_metrics"]:
            centre = m["centre"]
            if centre not in per_centre_dice:
                per_centre_dice[centre] = []
            per_centre_dice[centre].append(m["dice"])

        # Log progress
        if (step + 1) % config["experiment"]["log_every"] == 0:
            avg_loss = np.mean(epoch_losses[-50:])
            avg_dice = np.mean(epoch_metrics["dice"][-50:])
            print(f"  [{step+1}/{steps_per_epoch}] "
                  f"Meta-Loss: {avg_loss:.4f} | Dice: {avg_dice:.4f}")

    # Epoch summary
    summary = {
        "meta_loss": np.mean(epoch_losses),
        "dice": np.mean(epoch_metrics["dice"]),
        "iou": np.mean(epoch_metrics["iou"]),
        "per_centre_dice": {
            c: np.mean(v) for c, v in per_centre_dice.items()
        }
    }

    return summary


@torch.no_grad()
def evaluate_meta(
    maml: MAML,
    dataset: MultiCentrePolypDataset,
    config: dict,
    adaptation_steps: list = None
) -> dict:
    """
    Evaluate meta-learning model with adaptation on validation/test centres.

    For each centre:
    1. Sample support set
    2. Adapt model using inner loop
    3. Evaluate on remaining images (query set)
    4. Report metrics at each adaptation step
    """
    if adaptation_steps is None:
        adaptation_steps = config["evaluation"]["adaptation_steps"]

    max_steps = max(adaptation_steps)
    results = {}

    for centre_name in dataset.centre_names:
        print(f"  Evaluating on {centre_name}...")

        # Sample multiple evaluation episodes and average
        num_episodes = 5
        episode_results = []

        for ep in range(num_episodes):
            support, query, _ = dataset.sample_task(
                centre_name=centre_name,
                support_size=config["meta_learning"]["support_size"],
                query_size=min(config["meta_learning"]["query_size"], 16)
            )

            # Adapt and evaluate
            result = maml.adapt_and_evaluate(
                support_images=support["image"],
                support_masks=support["mask"],
                query_images=query["image"],
                query_masks=query["mask"],
                num_steps=max_steps
            )
            episode_results.append(result["step_metrics"])

        # Average across episodes
        avg_step_metrics = []
        for step_idx in range(len(episode_results[0])):
            step_avg = {}
            for key in episode_results[0][0]:
                values = [ep[step_idx][key] for ep in episode_results]
                step_avg[key] = np.mean(values)
            avg_step_metrics.append(step_avg)

        results[centre_name] = {
            "step_metrics": avg_step_metrics,
            "final_dice": avg_step_metrics[-1]["dice"],
            "final_iou": avg_step_metrics[-1]["iou"],
            "zero_shot_dice": avg_step_metrics[0]["dice"],
            "adaptation_curve": [m["dice"] for m in avg_step_metrics]
        }

        print(f"    0-shot Dice: {results[centre_name]['zero_shot_dice']:.4f} → "
              f"Adapted Dice: {results[centre_name]['final_dice']:.4f}")

    # Overall averages
    avg_dice = np.mean([r["final_dice"] for r in results.values()])
    avg_iou = np.mean([r["final_iou"] for r in results.values()])
    results["average"] = {"dice": avg_dice, "iou": avg_iou}

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Meta-Learning Training for Polyp Segmentation"
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--loco", type=str, default=None,
                        help="Leave-one-centre-out: name of held-out centre")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    set_seed(config["experiment"]["seed"])
    device = torch.device(
        config["experiment"]["device"]
        if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = config["experiment"]["name"]
    if args.loco:
        exp_name += f"_loco_{args.loco}"
    output_dir = args.output_dir or os.path.join(
        config["experiment"]["output_dir"], f"{exp_name}_{timestamp}"
    )
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(output_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    # ── DATA SETUP ──
    data_cfg = config["data"]

    # Determine train/val/test centres
    if args.loco:
        # LOCO: train on all except held-out, test on held-out
        all_centre_names = [c["name"] for c in data_cfg["centres"]]
        train_centre_names = [c for c in all_centre_names if c != args.loco]
        test_centre_names = [args.loco]
        print(f"\nLOCO Protocol: Training on {train_centre_names}")
        print(f"              Testing on {test_centre_names}")
    else:
        train_centre_names = data_cfg["train_centres"]
        test_centre_names = data_cfg["test_centres"]

    train_centre_configs = [c for c in data_cfg["centres"]
                             if c["name"] in train_centre_names]
    test_centre_configs = [c for c in data_cfg["centres"]
                            if c["name"] in test_centre_names]

    # Create meta-learning datasets
    train_dataset = MultiCentrePolypDataset(
        root_dir=data_cfg["root_dir"],
        centre_configs=train_centre_configs,
        split="train",
        image_size=data_cfg["image_size"]
    )

    test_dataset = MultiCentrePolypDataset(
        root_dir=data_cfg["root_dir"],
        centre_configs=test_centre_configs,
        split="test",
        image_size=data_cfg["image_size"],
        train_ratio=1.0  # Use all data for testing
    )

    # ── MODEL SETUP ──
    model = build_model(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {total_params:,} total params, {trainable_params:,} trainable")

    # ── META-LEARNER SETUP ──
    meta_cfg = config["meta_learning"]
    maml = MAML(
        model=model,
        inner_lr=meta_cfg["inner_lr"],
        inner_steps=meta_cfg["inner_steps"],
        first_order=meta_cfg["first_order"],
        use_faw=config["model"]["use_faw"]
    )

    # ── OPTIMIZER & SCHEDULER ──
    train_cfg = config["training"]
    optimizer = Adam(
        model.parameters(),
        lr=train_cfg["outer_lr"],
        weight_decay=train_cfg["weight_decay"]
    )
    scheduler = create_scheduler(optimizer, config)

    # Resume if needed
    start_epoch = 1
    best_dice = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_dice = ckpt.get("best_dice", 0.0)
        print(f"Resumed from epoch {start_epoch-1}, best Dice: {best_dice:.4f}")

    # ── TRAINING HISTORY ──
    history = {"train": [], "eval": []}

    # ══════════════════════════════════════════════
    # TRAINING LOOP
    # ══════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"Starting Meta-Learning Training")
    print(f"Inner LR: {meta_cfg['inner_lr']} | Inner Steps: {meta_cfg['inner_steps']}")
    print(f"Outer LR: {train_cfg['outer_lr']} | FAW: {config['model']['use_faw']}")
    print(f"{'='*60}")

    for epoch in range(start_epoch, train_cfg["epochs"] + 1):
        epoch_start = time.time()

        print(f"\n{'─'*60}")
        print(f"Epoch {epoch}/{train_cfg['epochs']} "
              f"(LR: {scheduler.get_last_lr()[0]:.6f})")
        print(f"{'─'*60}")

        # ── Train ──
        train_summary = train_meta_epoch(
            maml, train_dataset, optimizer, config, epoch
        )
        scheduler.step()

        print(f"\n  Train Summary: Meta-Loss: {train_summary['meta_loss']:.4f} "
              f"| Dice: {train_summary['dice']:.4f} "
              f"| IoU: {train_summary['iou']:.4f}")
        for centre, dice in train_summary["per_centre_dice"].items():
            print(f"    {centre}: Dice {dice:.4f}")

        history["train"].append(train_summary)

        # ── Evaluate ──
        if epoch % 5 == 0 or epoch == train_cfg["epochs"]:
            print(f"\n  Evaluating on test centres...")
            eval_results = evaluate_meta(maml, test_dataset, config)
            history["eval"].append({"epoch": epoch, **eval_results})

            avg_dice = eval_results["average"]["dice"]
            print(f"\n  Eval Average: Dice: {avg_dice:.4f}")

            # Save best model
            if avg_dice > best_dice:
                best_dice = avg_dice
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_dice": best_dice,
                    "eval_results": eval_results,
                    "config": config
                }, os.path.join(output_dir, "best_model.pth"))
                print(f"  ✓ New best model (Dice: {best_dice:.4f})")

        # Save periodic checkpoint
        if epoch % config["experiment"]["save_every"] == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_dice": best_dice
            }, os.path.join(output_dir, f"checkpoint_epoch{epoch}.pth"))

        epoch_time = time.time() - epoch_start
        print(f"\n  Epoch time: {epoch_time:.1f}s")

    # Save training history
    with open(os.path.join(output_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best Dice: {best_dice:.4f}")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
