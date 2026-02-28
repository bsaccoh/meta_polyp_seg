"""
utils/metrics.py
Evaluation metrics for polyp segmentation.
"""

import numpy as np
import torch


def compute_metrics(pred: torch.Tensor, target: torch.Tensor,
                     threshold: float = 0.5) -> dict:
    """
    Compute segmentation metrics for binary prediction.

    Args:
        pred: Predicted logits or probabilities [B, 1, H, W]
        target: Ground truth binary mask [B, 1, H, W]
        threshold: Binarization threshold

    Returns:
        Dictionary of metrics
    """
    # Binarize prediction
    if pred.requires_grad:
        pred = pred.detach()
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    target = target.float()

    # Flatten spatial dimensions
    pred_flat = pred_bin.view(pred_bin.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)

    # True positives, false positives, false negatives
    tp = (pred_flat * target_flat).sum(dim=1)
    fp = (pred_flat * (1 - target_flat)).sum(dim=1)
    fn = ((1 - pred_flat) * target_flat).sum(dim=1)
    tn = ((1 - pred_flat) * (1 - target_flat)).sum(dim=1)

    # Dice coefficient
    dice = (2 * tp + 1e-7) / (2 * tp + fp + fn + 1e-7)

    # IoU (Jaccard)
    iou = (tp + 1e-7) / (tp + fp + fn + 1e-7)

    # Precision & Recall
    precision = (tp + 1e-7) / (tp + fp + 1e-7)
    recall = (tp + 1e-7) / (tp + fn + 1e-7)

    # F2 score (weighs recall higher)
    f2 = (5 * precision * recall + 1e-7) / (4 * precision + recall + 1e-7)

    # MAE
    pred_prob = torch.sigmoid(pred).view(pred.shape[0], -1)
    mae = torch.abs(pred_prob - target_flat).mean(dim=1)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "precision": precision.mean().item(),
        "recall": recall.mean().item(),
        "f2": f2.mean().item(),
        "mae": mae.mean().item()
    }


class MetricTracker:
    """Tracks metrics across batches and computes averages."""

    def __init__(self, metric_names=None):
        if metric_names is None:
            metric_names = ["dice", "iou", "precision", "recall", "f2", "mae"]
        self.metric_names = metric_names
        self.reset()

    def reset(self):
        self.values = {name: [] for name in self.metric_names}
        self.count = 0

    def update(self, metrics: dict, n: int = 1):
        for name in self.metric_names:
            if name in metrics:
                self.values[name].append(metrics[name])
        self.count += n

    def compute(self) -> dict:
        return {
            name: np.mean(vals) if vals else 0.0
            for name, vals in self.values.items()
        }

    def summary(self) -> str:
        metrics = self.compute()
        parts = [f"{k}: {v:.4f}" for k, v in metrics.items()]
        return " | ".join(parts)
