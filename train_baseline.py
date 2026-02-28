"""
train_baseline.py
Standard (non-meta) training for polyp segmentation baseline.
Trains on all centres combined — used as a comparison baseline.

Usage:
    python train_baseline.py --config configs/config.yaml
"""

import os
import sys
import argparse
import random
import numpy as np
import yaml
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from data.datasets import get_standard_dataloader
from models.meta_seg_model import MetaPolypSegModel
from losses.seg_losses import CombinedSegLoss
from utils.metrics import compute_metrics, MetricTracker


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    tracker = MetricTracker()
    total_loss = 0.0

    for batch_idx, batch in enumerate(dataloader):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        # Forward pass
        outputs = model(images, deep_supervision=True)
        pred = outputs["pred"]
        deep_preds = outputs["deep_preds"]

        # Compute loss
        loss_dict = criterion(pred, masks, deep_preds)
        loss = loss_dict["total"]

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        metrics = compute_metrics(pred, masks)
        tracker.update(metrics)

        if (batch_idx + 1) % 20 == 0:
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f} | {tracker.summary()}")

    avg_loss = total_loss / len(dataloader)
    return avg_loss, tracker.compute()


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    tracker = MetricTracker()
    total_loss = 0.0

    for batch in dataloader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        outputs = model(images, deep_supervision=False)
        pred = outputs["pred"]

        loss_dict = criterion(pred, masks)
        total_loss += loss_dict["total"].item()

        metrics = compute_metrics(pred, masks)
        tracker.update(metrics)

    avg_loss = total_loss / len(dataloader)
    return avg_loss, tracker.compute()


def main():
    parser = argparse.ArgumentParser(description="Baseline Polyp Segmentation Training")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs/baseline")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    set_seed(config["experiment"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Data
    data_cfg = config["data"]
    train_centres = [c for c in data_cfg["centres"]
                     if c["name"] in data_cfg["train_centres"]]
    val_centres = [c for c in data_cfg["centres"]
                   if c["name"] in data_cfg["val_centres"]]

    train_loader = get_standard_dataloader(
        data_cfg["root_dir"], train_centres, split="train",
        image_size=data_cfg["image_size"], batch_size=16,
        num_workers=data_cfg["num_workers"]
    )
    val_loader = get_standard_dataloader(
        data_cfg["root_dir"], val_centres, split="val",
        image_size=data_cfg["image_size"], batch_size=16,
        num_workers=data_cfg["num_workers"]
    )

    # Model (without FAW for baseline)
    model = MetaPolypSegModel(
        encoder_name=config["model"]["encoder"],
        pretrained=config["model"]["pretrained"],
        decoder_channels=config["model"]["decoder_channels"],
        use_aspp=config["model"]["use_aspp"],
        use_faw=False,  # No FAW for baseline
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss, optimizer, scheduler
    train_cfg = config["training"]
    criterion = CombinedSegLoss(
        bce_weight=train_cfg["loss"]["bce_weight"],
        dice_weight=train_cfg["loss"]["dice_weight"],
        focal_weight=train_cfg["loss"]["focal_weight"],
    )
    optimizer = Adam(model.parameters(), lr=train_cfg["outer_lr"],
                     weight_decay=train_cfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg["scheduler_T_max"])

    # Training loop
    best_dice = 0.0
    for epoch in range(1, train_cfg["epochs"] + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{train_cfg['epochs']}")
        print(f"{'='*60}")

        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"\n  Train Loss: {train_loss:.4f} | Dice: {train_metrics['dice']:.4f}"
              f" | IoU: {train_metrics['iou']:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Dice: {val_metrics['dice']:.4f}"
              f" | IoU: {val_metrics['iou']:.4f}")

        # Save best model
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_dice": best_dice,
                "config": config
            }, os.path.join(args.output_dir, "best_model.pth"))
            print(f"  ✓ New best model saved (Dice: {best_dice:.4f})")

        # Save checkpoint periodically
        if epoch % config["experiment"]["save_every"] == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }, os.path.join(args.output_dir, f"checkpoint_epoch{epoch}.pth"))

    print(f"\nTraining complete. Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
