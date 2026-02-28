"""
losses/seg_losses.py
Combined segmentation losses for polyp segmentation.
Includes BCE, Dice, Focal, and deep supervision weighting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryDiceLoss(nn.Module):
    """Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)

        intersection = (pred_flat * target_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )
        return 1.0 - dice


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance (polyp vs background)."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        pred_prob = torch.sigmoid(pred)
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


class CombinedSegLoss(nn.Module):
    """
    Combined segmentation loss with deep supervision support.

    L_total = w_bce * BCE + w_dice * Dice + w_focal * Focal

    For deep supervision, auxiliary losses are weighted by decreasing factors.
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_weight: float = 0.5,
        focal_gamma: float = 2.0,
        deep_supervision_weights: list = [0.4, 0.3, 0.2, 0.1]
    ):
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.ds_weights = deep_supervision_weights

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = BinaryDiceLoss()
        self.focal = FocalLoss(gamma=focal_gamma)

    def compute_single_loss(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute combined loss for a single prediction-target pair."""
        loss = 0.0
        if self.bce_weight > 0:
            loss += self.bce_weight * self.bce(pred, target)
        if self.dice_weight > 0:
            loss += self.dice_weight * self.dice(pred, target)
        if self.focal_weight > 0:
            loss += self.focal_weight * self.focal(pred, target)
        return loss

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        deep_preds: list = None
    ) -> dict:
        """
        Compute total loss with optional deep supervision.

        Args:
            pred: Main prediction [B, 1, H, W]
            target: Ground truth mask [B, 1, H, W]
            deep_preds: List of auxiliary predictions

        Returns:
            dict with 'total', 'main', and 'deep_supervision' losses
        """
        # Main loss
        main_loss = self.compute_single_loss(pred, target)

        # Deep supervision losses
        ds_loss = torch.tensor(0.0, device=pred.device)
        if deep_preds:
            for i, dp in enumerate(deep_preds):
                if i < len(self.ds_weights):
                    dp_resized = F.interpolate(
                        dp, size=target.shape[2:],
                        mode="bilinear", align_corners=False
                    )
                    ds_loss += self.ds_weights[i] * self.compute_single_loss(
                        dp_resized, target
                    )

        total = main_loss + ds_loss

        return {
            "total": total,
            "main": main_loss.detach(),
            "deep_supervision": ds_loss.detach()
        }
