"""
models/decoder.py
U-Net style decoder with skip connections and deep supervision.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoderBlock(nn.Module):
    """Single decoder block: upsample + concat skip + conv layers."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            # Handle size mismatches
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear",
                                  align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetDecoder(nn.Module):
    """
    U-Net decoder with 4 upsampling stages and deep supervision.
    Produces segmentation maps at multiple scales for auxiliary losses.
    """

    def __init__(
        self,
        encoder_channels: list = [64, 128, 256, 512],
        decoder_channels: list = [256, 128, 64, 32],
        num_classes: int = 1
    ):
        super().__init__()

        # Decoder blocks (bottom-up)
        self.blocks = nn.ModuleList()
        in_ch = encoder_channels[-1]  # Start from bottleneck

        for i, (skip_ch, out_ch) in enumerate(
            zip(reversed(encoder_channels[:-1]), decoder_channels[:-1])
        ):
            self.blocks.append(DecoderBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch

        # Final block (no skip connection from encoder)
        self.blocks.append(DecoderBlock(in_ch, 0, decoder_channels[-1]))

        # Segmentation heads at multiple scales (deep supervision)
        self.seg_heads = nn.ModuleList()
        for ch in decoder_channels:
            self.seg_heads.append(
                nn.Conv2d(ch, num_classes, kernel_size=1)
            )

        # Final segmentation head
        self.final_head = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], decoder_channels[-1], 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels[-1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels[-1], num_classes, 1)
        )

    def forward(self, features: list, return_deep_supervision: bool = True):
        """
        Args:
            features: List of encoder features [f1, f2, f3, f4] (low to high level)
            return_deep_supervision: If True, return predictions at all scales

        Returns:
            pred: Main prediction [B, 1, H/4, W/4]
            deep_preds: List of auxiliary predictions (if deep supervision)
        """
        # Reverse features so we go from bottleneck to shallow
        encoder_features = list(reversed(features))  # [f4, f3, f2, f1]

        x = encoder_features[0]
        deep_preds = []

        for i, block in enumerate(self.blocks):
            skip = encoder_features[i + 1] if i + 1 < len(encoder_features) else None
            x = block(x, skip)
            deep_preds.append(self.seg_heads[i](x))

        # Final prediction
        pred = self.final_head(x)

        if return_deep_supervision:
            return pred, deep_preds
        return pred
