"""
meta_learning/maml.py
Model-Agnostic Meta-Learning (MAML) with Fast Adaptation Weights.

This implements the complete MAML training loop with:
- Inner loop: Task-specific adaptation using support sets
- Outer loop: Meta-optimization using query set losses
- FAW integration: Learnable learning rates and gradient modulation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from collections import OrderedDict
from copy import deepcopy
from typing import List, Tuple, Dict

from losses.seg_losses import CombinedSegLoss
from utils.metrics import compute_metrics


class MAML:
    """
    MAML with Fast Adaptation Weights for Polyp Segmentation.

    Key Algorithm:
    ─────────────────────────────────────────────────
    For each meta-step:
        For each task T_i (centre):
            1. Clone model parameters: θ' = θ
            2. Inner loop (K steps on support set):
               - Forward pass on support set
               - Compute loss L_support
               - Compute gradients ∇_θ' L_support
               - [FAW] Modulate gradients with learned scales
               - [FAW] Use per-parameter learning rates
               - Update: θ' ← θ' - α_i ⊙ ∇_θ' L_support
            3. Evaluate adapted model on query set: L_query(θ')

        Outer update: θ ← θ - β ∇_θ Σ_i L_query(θ'_i)
    ─────────────────────────────────────────────────
    """

    def __init__(
        self,
        model: nn.Module,
        inner_lr: float = 0.01,
        inner_steps: int = 5,
        first_order: bool = False,
        use_faw: bool = True
    ):
        self.model = model
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.first_order = first_order
        self.use_faw = use_faw

        self.loss_fn = CombinedSegLoss()

    def inner_loop(
        self,
        support_images: torch.Tensor,
        support_masks: torch.Tensor,
        num_steps: int = None
    ) -> Tuple[OrderedDict, List[float]]:
        """
        Perform inner-loop adaptation on a single task's support set.

        Args:
            support_images: Support set images [B, 3, H, W]
            support_masks: Support set masks [B, 1, H, W]
            num_steps: Override number of inner steps

        Returns:
            adapted_params: Updated parameters after adaptation
            inner_losses: Loss at each inner step
        """
        if num_steps is None:
            num_steps = self.inner_steps

        # Clone parameters for this task
        adapted_params = OrderedDict()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                adapted_params[name] = param.clone()

        # Get FAW learning rates if available
        if self.use_faw and hasattr(self.model, 'faw'):
            faw_lrs = self.model.faw.get_inner_lrs()
        else:
            faw_lrs = {}

        inner_losses = []

        for step in range(num_steps):
            # Forward pass with adapted parameters
            # We need to temporarily set the model parameters
            original_params = {}
            for name, param in self.model.named_parameters():
                if name in adapted_params:
                    original_params[name] = param.data.clone()
                    param.data = adapted_params[name].data

            # Forward pass
            outputs = self.model(support_images, deep_supervision=(step == 0))
            pred = outputs["pred"]
            deep_preds = outputs.get("deep_preds", [])

            # Compute loss
            loss_dict = self.loss_fn(pred, support_masks,
                                      deep_preds if step == 0 else None)
            loss = loss_dict["total"]
            inner_losses.append(loss.item())

            # Compute gradients
            grads = torch.autograd.grad(
                loss,
                [adapted_params[name] for name in adapted_params],
                create_graph=not self.first_order,
                allow_unused=True
            )

            # Restore original parameters
            for name, param in self.model.named_parameters():
                if name in original_params:
                    param.data = original_params[name]

            # Update adapted parameters with (optionally modulated) gradients
            updated_params = OrderedDict()
            for (name, param), grad in zip(adapted_params.items(), grads):
                if grad is None:
                    updated_params[name] = param
                    continue

                # Determine learning rate
                stage_key = self._get_stage_key(name)
                if stage_key and stage_key in faw_lrs:
                    lr = faw_lrs[stage_key]
                else:
                    lr = self.inner_lr

                # Gradient clipping for stability
                grad = torch.clamp(grad, -10.0, 10.0)

                # SGD update
                updated_params[name] = param - lr * grad

            adapted_params = updated_params

        return adapted_params, inner_losses

    def meta_step(
        self,
        tasks: List[Tuple],
        optimizer: torch.optim.Optimizer,
        scaler: GradScaler = None
    ) -> Dict:
        """
        Perform one meta-learning step (outer loop update).

        Args:
            tasks: List of (support_batch, query_batch, centre_name)
            optimizer: Outer loop optimizer
            scaler: GradScaler for mixed precision

        Returns:
            Dictionary with losses and metrics
        """
        self.model.train()
        optimizer.zero_grad()

        meta_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        all_metrics = []
        all_inner_losses = []
        task_losses = []

        for support_batch, query_batch, centre_name in tasks:
            support_images = support_batch["image"]
            support_masks = support_batch["mask"]
            query_images = query_batch["image"]
            query_masks = query_batch["mask"]

            # Ensure on correct device
            device = next(self.model.parameters()).device
            support_images = support_images.to(device)
            support_masks = support_masks.to(device)
            query_images = query_images.to(device)
            query_masks = query_masks.to(device)

            # ── INNER LOOP: Adapt to this task ──
            adapted_params, inner_losses = self.inner_loop(
                support_images, support_masks
            )
            all_inner_losses.append(inner_losses)

            # ── QUERY EVALUATION: Compute loss with adapted params ──
            # Temporarily set adapted parameters
            original_params = {}
            for name, param in self.model.named_parameters():
                if name in adapted_params:
                    original_params[name] = param.data.clone()
                    param.data = adapted_params[name].data

            # Forward on query set
            outputs = self.model(query_images, deep_supervision=False)
            query_pred = outputs["pred"]

            # Query loss
            loss_dict = self.loss_fn(query_pred, query_masks)
            query_loss = loss_dict["total"]
            task_losses.append(query_loss.item())

            # Accumulate meta loss
            meta_loss = meta_loss + query_loss

            # Compute metrics
            metrics = compute_metrics(query_pred, query_masks)
            metrics["centre"] = centre_name
            all_metrics.append(metrics)

            # Restore original parameters
            for name, param in self.model.named_parameters():
                if name in original_params:
                    param.data = original_params[name]

        # Average meta loss across tasks
        meta_loss = meta_loss / len(tasks)

        # ── OUTER LOOP: Meta update ──
        meta_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        optimizer.step()

        # Aggregate metrics
        avg_metrics = {
            "dice": sum(m["dice"] for m in all_metrics) / len(all_metrics),
            "iou": sum(m["iou"] for m in all_metrics) / len(all_metrics),
        }

        return {
            "meta_loss": meta_loss.item(),
            "task_losses": task_losses,
            "inner_losses": all_inner_losses,
            "metrics": avg_metrics,
            "per_centre_metrics": all_metrics
        }

    def adapt_and_evaluate(
        self,
        support_images: torch.Tensor,
        support_masks: torch.Tensor,
        query_images: torch.Tensor,
        query_masks: torch.Tensor,
        num_steps: int = None
    ) -> Dict:
        """
        Adapt to a new task and evaluate. Used during validation/testing.

        Returns metrics at each adaptation step to show learning curves.
        """
        self.model.eval()
        device = next(self.model.parameters()).device

        support_images = support_images.to(device)
        support_masks = support_masks.to(device)
        query_images = query_images.to(device)
        query_masks = query_masks.to(device)

        if num_steps is None:
            num_steps = self.inner_steps

        # Evaluate BEFORE adaptation (0-shot)
        with torch.no_grad():
            outputs = self.model(query_images, deep_supervision=False)
            metrics_0 = compute_metrics(outputs["pred"], query_masks)

        step_metrics = [metrics_0]

        # Adapt step by step, evaluating at each step
        adapted_params = OrderedDict()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                adapted_params[name] = param.clone()

        faw_lrs = {}
        if self.use_faw and hasattr(self.model, 'faw'):
            faw_lrs = self.model.faw.get_inner_lrs()

        for step in range(num_steps):
            # Set adapted params
            original_params = {}
            for name, param in self.model.named_parameters():
                if name in adapted_params:
                    original_params[name] = param.data.clone()
                    param.data = adapted_params[name].data

            # Forward on support set
            self.model.train()
            outputs = self.model(support_images, deep_supervision=False)
            loss = self.loss_fn(outputs["pred"], support_masks)["total"]

            # Compute gradients
            grads = torch.autograd.grad(
                loss,
                [adapted_params[name] for name in adapted_params],
                allow_unused=True
            )

            # Restore
            for name, param in self.model.named_parameters():
                if name in original_params:
                    param.data = original_params[name]

            # Update
            updated = OrderedDict()
            for (name, param), grad in zip(adapted_params.items(), grads):
                if grad is None:
                    updated[name] = param
                    continue
                stage_key = self._get_stage_key(name)
                lr = faw_lrs.get(stage_key, self.inner_lr) if stage_key else self.inner_lr
                updated[name] = param - lr * torch.clamp(grad, -10, 10)
            adapted_params = updated

            # Evaluate on query with adapted params
            for name, param in self.model.named_parameters():
                if name in adapted_params:
                    param.data = adapted_params[name].data

            self.model.eval()
            with torch.no_grad():
                outputs = self.model(query_images, deep_supervision=False)
                metrics_step = compute_metrics(outputs["pred"], query_masks)
                step_metrics.append(metrics_step)

            # Restore again
            for name, param in self.model.named_parameters():
                if name in original_params:
                    param.data = original_params[name]

        return {
            "step_metrics": step_metrics,  # Metrics at step 0, 1, ..., K
            "final_metrics": step_metrics[-1]
        }

    @staticmethod
    def _get_stage_key(param_name: str) -> str:
        """Map parameter name to FAW stage key."""
        if "layer1" in param_name:
            return "stage_0"
        elif "layer2" in param_name:
            return "stage_1"
        elif "layer3" in param_name:
            return "stage_2"
        elif "layer4" in param_name:
            return "stage_3"
        elif "decoder" in param_name:
            return "decoder"
        elif "head" in param_name or "seg_head" in param_name or "final" in param_name:
            return "head"
        return None
