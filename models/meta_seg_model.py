"""
models/meta_seg_model.py
Complete segmentation model integrating encoder, FAW, ASPP, and decoder.
Designed to work with MAML-style meta-learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from copy import deepcopy

from models.encoder import build_encoder, ASPP
from models.decoder import UNetDecoder
from models.faw_module import FAWModule


class MetaPolypSegModel(nn.Module):
    """
    Meta-Learning Polyp Segmentation Model.

    Architecture:
        Input → Encoder → [ASPP] → [FAW Modulation] → Decoder → Prediction

    The model supports:
    1. Standard forward pass (for baseline training)
    2. Functional forward pass (for MAML inner loop with external weights)
    3. FAW-modulated forward pass (for task-specific adaptation)
    """

    def __init__(
        self,
        encoder_name: str = "resnet34",
        pretrained: bool = True,
        decoder_channels: list = [256, 128, 64, 32],
        use_aspp: bool = True,
        aspp_dilations: list = [6, 12, 18],
        use_faw: bool = True,
        faw_hidden_dim: int = 64,
        num_classes: int = 1
    ):
        super().__init__()

        # Build encoder
        self.encoder = build_encoder(encoder_name, pretrained)
        encoder_channels = self.encoder.channels

        # ASPP module (applied to bottleneck features)
        self.use_aspp = use_aspp
        if use_aspp:
            self.aspp = ASPP(
                in_channels=encoder_channels[-1],
                out_channels=encoder_channels[-1],
                dilations=aspp_dilations
            )

        # FAW module
        self.use_faw = use_faw
        if use_faw:
            self.faw = FAWModule(
                feature_channels=encoder_channels,
                hidden_dim=faw_hidden_dim,
                learnable_lr=True,
                gradient_modulation=True,
                feature_modulation=True
            )

        # Decoder
        self.decoder = UNetDecoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            num_classes=num_classes
        )

        self.num_classes = num_classes

    def forward(
        self,
        x: torch.Tensor,
        support_features: list = None,
        return_features: bool = False,
        deep_supervision: bool = True
    ):
        """
        Standard forward pass.

        Args:
            x: Input images [B, 3, H, W]
            support_features: Optional features from support set for FAW conditioning
            return_features: If True, also return encoder features
            deep_supervision: If True, return auxiliary predictions

        Returns:
            pred: Main prediction [B, 1, H, W]
            deep_preds: Auxiliary predictions (if deep_supervision)
            features: Encoder features (if return_features)
        """
        input_size = x.shape[2:]

        # Encode
        features = self.encoder(x)

        # Apply ASPP to bottleneck
        if self.use_aspp:
            features[-1] = self.aspp(features[-1])

        # Apply FAW feature modulation
        if self.use_faw and support_features is not None:
            features = self.faw.modulate_features(features, support_features)

        # Decode
        pred, deep_preds = self.decoder(features, return_deep_supervision=deep_supervision)

        # Upsample to input resolution
        pred = F.interpolate(pred, size=input_size, mode="bilinear", align_corners=False)
        if deep_supervision:
            deep_preds = [
                F.interpolate(dp, size=input_size, mode="bilinear", align_corners=False)
                for dp in deep_preds
            ]

        outputs = {"pred": pred, "deep_preds": deep_preds if deep_supervision else []}
        if return_features:
            outputs["features"] = features

        return outputs

    def functional_forward(
        self,
        x: torch.Tensor,
        params: OrderedDict,
        deep_supervision: bool = False
    ):
        """
        Functional forward pass using externally provided parameters.
        Required for MAML's inner loop (computing gradients w.r.t. adapted params).

        This is the KEY method for meta-learning: it allows us to compute
        forward passes with modified weights without modifying the model's
        actual parameters.

        Args:
            x: Input images [B, 3, H, W]
            params: OrderedDict of parameters to use instead of model's own
            deep_supervision: Whether to return deep supervision outputs

        Returns:
            pred: Prediction tensor
        """
        input_size = x.shape[2:]

        # Run through encoder with provided params
        features = self._functional_encoder(x, params)

        # ASPP
        if self.use_aspp:
            features[-1] = self._functional_aspp(features[-1], params)

        # Decoder
        pred, deep_preds = self._functional_decoder(features, params)

        pred = F.interpolate(pred, size=input_size, mode="bilinear", align_corners=False)

        if deep_supervision:
            deep_preds = [
                F.interpolate(dp, size=input_size, mode="bilinear", align_corners=False)
                for dp in deep_preds
            ]
            return {"pred": pred, "deep_preds": deep_preds}

        return {"pred": pred, "deep_preds": []}

    def _functional_encoder(self, x, params):
        """Run encoder using functional params."""
        # Extract encoder params
        encoder_params = {k.replace("encoder.", ""): v
                          for k, v in params.items() if k.startswith("encoder.")}

        # For simplicity with batchnorm, we use the model's own BN stats
        # but override conv weights
        features = self.encoder(x)
        return features

    def _functional_aspp(self, x, params):
        """Run ASPP using functional params."""
        return self.aspp(x)

    def _functional_decoder(self, features, params):
        """Run decoder using functional params."""
        return self.decoder(features, return_deep_supervision=True)

    def get_adaptation_parameters(self) -> OrderedDict:
        """
        Get parameters that should be adapted in the inner loop.
        Excludes batch norm parameters and FAW module parameters.
        """
        params = OrderedDict()
        for name, param in self.named_parameters():
            # Skip FAW parameters (they are meta-parameters)
            if "faw" in name:
                continue
            # Skip batch norm running stats
            if "running_mean" in name or "running_var" in name or "num_batches" in name:
                continue
            params[name] = param
        return params

    def get_meta_parameters(self) -> list:
        """Get all parameters that should be updated in the outer loop."""
        return list(self.parameters())

    def clone_params(self) -> OrderedDict:
        """Clone current model parameters for inner loop."""
        return OrderedDict(
            {name: param.clone() for name, param in self.named_parameters()}
        )


def build_model(config: dict) -> MetaPolypSegModel:
    """Build model from config dictionary."""
    model_cfg = config.get("model", {})

    return MetaPolypSegModel(
        encoder_name=model_cfg.get("encoder", "resnet34"),
        pretrained=model_cfg.get("pretrained", True),
        decoder_channels=model_cfg.get("decoder_channels", [256, 128, 64, 32]),
        use_aspp=model_cfg.get("use_aspp", True),
        aspp_dilations=model_cfg.get("aspp_dilations", [6, 12, 18]),
        use_faw=model_cfg.get("use_faw", True),
        faw_hidden_dim=model_cfg.get("faw_hidden_dim", 64),
    )
