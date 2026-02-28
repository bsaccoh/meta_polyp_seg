"""
models/encoder.py
Feature extraction encoders for polyp segmentation.
Supports ResNet-34/50 and PVT-v2 backbones.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNetEncoder(nn.Module):
    """
    ResNet encoder that extracts multi-scale features.
    Returns features at 4 scales: 1/4, 1/8, 1/16, 1/32 of input resolution.
    """

    def __init__(self, backbone: str = "resnet34", pretrained: bool = True):
        super().__init__()

        if backbone == "resnet34":
            resnet = models.resnet34(
                weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            )
            self.channels = [64, 128, 256, 512]
        elif backbone == "resnet50":
            resnet = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            )
            self.channels = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Stem: conv1 + bn1 + relu + maxpool
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )

        # Feature extraction stages
        self.layer1 = resnet.layer1  # 1/4 resolution
        self.layer2 = resnet.layer2  # 1/8 resolution
        self.layer3 = resnet.layer3  # 1/16 resolution
        self.layer4 = resnet.layer4  # 1/32 resolution

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, 3, H, W]
        Returns:
            List of feature maps at 4 scales
        """
        x = self.stem(x)
        f1 = self.layer1(x)   # [B, C1, H/4, W/4]
        f2 = self.layer2(f1)  # [B, C2, H/8, W/8]
        f3 = self.layer3(f2)  # [B, C3, H/16, W/16]
        f4 = self.layer4(f3)  # [B, C4, H/32, W/32]

        return [f1, f2, f3, f4]


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling for multi-scale context aggregation.
    Applies parallel dilated convolutions and global average pooling.
    """

    def __init__(self, in_channels: int, out_channels: int = 256,
                 dilations: list = [6, 12, 18]):
        super().__init__()

        modules = []
        # 1x1 convolution
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))

        # Dilated convolutions
        for dilation in dilations:
            modules.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3,
                          padding=dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))

        # Global average pooling branch
        modules.append(nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))

        self.convs = nn.ModuleList(modules)

        # Projection after concatenation
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(dilations) + 2), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        results = []
        for conv in self.convs[:-1]:
            results.append(conv(x))

        # Global pooling branch — upsample to spatial size
        gap = self.convs[-1](x)
        gap = nn.functional.interpolate(
            gap, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        results.append(gap)

        x = torch.cat(results, dim=1)
        return self.project(x)


def build_encoder(backbone: str = "resnet34", pretrained: bool = True):
    """Factory function to build encoder."""
    if backbone in ["resnet34", "resnet50"]:
        return ResNetEncoder(backbone=backbone, pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}. Use resnet34 or resnet50.")
