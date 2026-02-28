"""
models/faw_module.py
Fast Adaptation Weights (FAW) Module.

This is the CORE NOVEL COMPONENT of the project. The FAW module enhances
standard MAML by providing:

1. Learnable per-parameter learning rates (meta-learned alpha)
2. Gradient modulation — scales gradients during inner-loop adaptation
3. Feature-wise affine transformation — task-specific feature adjustment

The key insight: instead of using a single fixed learning rate for inner-loop
adaptation across ALL parameters, we learn which parameters should adapt
quickly (large alpha) and which should remain stable (small alpha), along
with directional modulation of how gradients flow.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class FAWModule(nn.Module):
    """
    Fast Adaptation Weights Module.

    Generates task-conditioned modulation parameters that control:
    - Per-parameter adaptation rates
    - Feature-wise scaling (gamma) and shifting (beta)
    - Gradient flow modulation during inner-loop updates
    """

    def __init__(
        self,
        feature_channels: list = [64, 128, 256, 512],
        hidden_dim: int = 64,
        learnable_lr: bool = True,
        gradient_modulation: bool = True,
        feature_modulation: bool = True
    ):
        super().__init__()

        self.feature_channels = feature_channels
        self.learnable_lr = learnable_lr
        self.gradient_modulation = gradient_modulation
        self.feature_modulation = feature_modulation

        # ============================================================
        # 1. LEARNABLE PER-PARAMETER LEARNING RATES
        # Instead of a scalar alpha, we learn alpha_i for parameter groups
        # ============================================================
        if learnable_lr:
            # One learning rate per encoder stage + decoder
            self.inner_lrs = nn.ParameterDict()
            for i, ch in enumerate(feature_channels):
                # Initialize near the base inner_lr (0.01)
                # Use log-space for stability
                self.inner_lrs[f"stage_{i}"] = nn.Parameter(
                    torch.ones(1) * (-2.0)  # exp(-2) ≈ 0.01
                )
            self.inner_lrs["decoder"] = nn.Parameter(torch.ones(1) * (-2.0))
            self.inner_lrs["head"] = nn.Parameter(torch.ones(1) * (-1.5))

        # ============================================================
        # 2. GRADIENT MODULATION NETWORK
        # Learns to scale/gate gradients during inner-loop adaptation.
        # Uses a lightweight network conditioned on task statistics.
        # ============================================================
        if gradient_modulation:
            # Task encoder: compresses task statistics into a conditioning vector
            self.task_encoder = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )

            # Gradient modulators for each feature scale
            self.grad_modulators = nn.ModuleDict()
            for i, ch in enumerate(feature_channels):
                self.grad_modulators[f"stage_{i}"] = nn.Sequential(
                    nn.Linear(ch, hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, ch),
                    nn.Sigmoid()  # Output in [0, 1] to scale gradients
                )

        # ============================================================
        # 3. FEATURE-WISE AFFINE TRANSFORMATION (FiLM)
        # Generates gamma (scale) and beta (shift) per feature channel,
        # conditioned on the task. This allows the network to modulate
        # its representations for each centre/task.
        # ============================================================
        if feature_modulation:
            self.film_generators = nn.ModuleDict()
            for i, ch in enumerate(feature_channels):
                self.film_generators[f"stage_{i}"] = FiLMGenerator(
                    in_channels=ch,
                    hidden_dim=hidden_dim,
                    out_channels=ch
                )

    def get_inner_lrs(self) -> dict:
        """
        Get per-parameter-group learning rates.
        Returns dict mapping parameter group names to their learning rates.
        """
        if not self.learnable_lr:
            return {}

        lrs = {}
        for name, param in self.inner_lrs.items():
            lrs[name] = torch.exp(param)  # Ensure positive LRs
        return lrs

    def modulate_gradients(
        self,
        gradients: OrderedDict,
        features: list
    ) -> OrderedDict:
        """
        Modulate gradients using task-conditioned scaling.

        Args:
            gradients: OrderedDict of parameter gradients
            features: List of feature maps from the current forward pass

        Returns:
            Modulated gradients
        """
        if not self.gradient_modulation:
            return gradients

        # Compute task-conditioned modulation scales
        modulation_scales = {}
        for i, feat in enumerate(features):
            task_stats = self.task_encoder(feat)  # [B, C]
            task_stats = task_stats.mean(dim=0, keepdim=True)  # Average over batch
            scale = self.grad_modulators[f"stage_{i}"](task_stats)  # [1, C]
            modulation_scales[f"stage_{i}"] = scale.squeeze()

        # Apply modulation to matching gradients
        modulated = OrderedDict()
        for name, grad in gradients.items():
            if grad is None:
                modulated[name] = None
                continue

            # Match parameter to its stage
            stage_key = self._match_param_to_stage(name)
            if stage_key and stage_key in modulation_scales:
                scale = modulation_scales[stage_key]
                # Reshape scale to match gradient dimensions
                if grad.dim() >= 2 and scale.numel() == grad.shape[0]:
                    shape = [grad.shape[0]] + [1] * (grad.dim() - 1)
                    grad = grad * scale.view(*shape)

            modulated[name] = grad

        return modulated

    def modulate_features(
        self,
        features: list,
        support_features: list = None
    ) -> list:
        """
        Apply FiLM (Feature-wise Linear Modulation) to features.
        Generates task-specific gamma and beta for each feature scale.

        Args:
            features: List of feature maps to modulate
            support_features: Optional support set features for conditioning

        Returns:
            Modulated feature maps
        """
        if not self.feature_modulation:
            return features

        modulated = []
        conditioning = support_features if support_features else features

        for i, feat in enumerate(features):
            key = f"stage_{i}"
            if key in self.film_generators:
                cond = conditioning[i] if i < len(conditioning) else feat
                gamma, beta = self.film_generators[key](cond)
                # FiLM: y = gamma * x + beta
                feat = gamma * feat + beta
            modulated.append(feat)

        return modulated

    @staticmethod
    def _match_param_to_stage(param_name: str) -> str:
        """Map a parameter name to its encoder stage."""
        if "layer1" in param_name:
            return "stage_0"
        elif "layer2" in param_name:
            return "stage_1"
        elif "layer3" in param_name:
            return "stage_2"
        elif "layer4" in param_name:
            return "stage_3"
        elif "decoder" in param_name or "block" in param_name:
            return "decoder"
        elif "head" in param_name:
            return "head"
        return None


class FiLMGenerator(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) Generator.
    Produces scale (gamma) and shift (beta) parameters conditioned
    on input features (typically from the support set).

    Reference: Perez et al., "FiLM: Visual Reasoning with a General
    Conditioning Layer", AAAI 2018
    """

    def __init__(self, in_channels: int, hidden_dim: int, out_channels: int):
        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.gamma_net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_channels)
        )

        self.beta_net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_channels)
        )

        # Initialize gamma near 1, beta near 0 (identity transform)
        nn.init.ones_(self.gamma_net[-1].weight.data * 0.01 + 1.0)
        nn.init.zeros_(self.gamma_net[-1].bias.data)
        nn.init.zeros_(self.beta_net[-1].weight.data)
        nn.init.zeros_(self.beta_net[-1].bias.data)

    def forward(self, x):
        """
        Args:
            x: Conditioning features [B, C, H, W]
        Returns:
            gamma: Scale parameters [B, C, 1, 1]
            beta: Shift parameters [B, C, 1, 1]
        """
        # Global average pool → condition vector
        condition = self.pool(x).squeeze(-1).squeeze(-1)  # [B, C]
        condition = condition.mean(dim=0, keepdim=True)    # Task-level stats

        gamma = self.gamma_net(condition).unsqueeze(-1).unsqueeze(-1)  # [1, C, 1, 1]
        beta = self.beta_net(condition).unsqueeze(-1).unsqueeze(-1)    # [1, C, 1, 1]

        # Broadcast across batch
        gamma = gamma.expand_as(x)
        beta = beta.expand_as(x)

        return gamma, beta
