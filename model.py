"""
model.py

ESRGAN-style RRDB Generator (4x upscale), U-Net / PatchGAN Discriminators
with Spectral Normalization, VGG19 Perceptual Loss, and Relativistic GAN Loss.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torchvision.models import VGG19_Weights, vgg19


# ---------------------------------------------------------------------------
# Generator: ESRGAN RRDBNet (4x Upscale)
# ---------------------------------------------------------------------------
class ResidualDenseBlock(nn.Module):
    """5-layer Dense Block with residual scaling (0.2)."""

    def __init__(self, nf: int = 64, gc: int = 32, bias: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        for m in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]:
            nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
            m.weight.data *= 0.1
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, nf: int = 64, gc: int = 32) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """ESRGAN Generator for 4x super-resolution & restoration."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_features: int = 64,
        num_rrdb: int = 23,
        growth_channels: int = 32,
    ) -> None:
        super().__init__()
        self.conv_first = nn.Conv2d(in_channels, num_features, 3, 1, 1, bias=True)
        self.body = nn.Sequential(*[RRDB(num_features, growth_channels) for _ in range(num_rrdb)])
        self.conv_body = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)

        # 4x upsampling (two 2x nearest-neighbor + conv blocks)
        self.upconv1 = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)
        self.conv_hr = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(num_features, out_channels, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fea = self.conv_first(x)
        trunk = self.conv_body(self.body(fea))
        fea = fea + trunk

        fea = self.lrelu(self.upconv1(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.lrelu(self.upconv2(F.interpolate(fea, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(fea)))
        return torch.clamp(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Discriminators: U-Net (with Spectral Norm) and PatchGAN
# ---------------------------------------------------------------------------
class UNetDiscriminatorSN(nn.Module):
    """U-Net Discriminator with Spectral Normalization (Real-ESRGAN style)."""

    def __init__(self, in_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        norm = spectral_norm
        self.conv0 = nn.Conv2d(in_channels, base_channels, 3, 1, 1)

        # Downsample path
        self.conv1 = norm(nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1, bias=False))
        self.conv2 = norm(nn.Conv2d(base_channels * 2, base_channels * 4, 4, 2, 1, bias=False))
        self.conv3 = norm(nn.Conv2d(base_channels * 4, base_channels * 8, 4, 2, 1, bias=False))

        # Upsample path
        self.conv4 = norm(nn.Conv2d(base_channels * 8, base_channels * 4, 3, 1, 1, bias=False))
        self.conv5 = norm(nn.Conv2d(base_channels * 4, base_channels * 2, 3, 1, 1, bias=False))
        self.conv6 = norm(nn.Conv2d(base_channels * 2, base_channels, 3, 1, 1, bias=False))

        # Refinement
        self.conv7 = norm(nn.Conv2d(base_channels, base_channels, 3, 1, 1, bias=False))
        self.conv8 = norm(nn.Conv2d(base_channels, base_channels, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(base_channels, 1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = F.leaky_relu(self.conv0(x), 0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), 0.2, inplace=True)
        x2 = F.leaky_relu(self.conv2(x1), 0.2, inplace=True)
        x3 = F.leaky_relu(self.conv3(x2), 0.2, inplace=True)

        x3_up = F.interpolate(x3, scale_factor=2, mode="bilinear", align_corners=False)
        x4 = F.leaky_relu(self.conv4(x3_up), 0.2, inplace=True) + x2

        x4_up = F.interpolate(x4, scale_factor=2, mode="bilinear", align_corners=False)
        x5 = F.leaky_relu(self.conv5(x4_up), 0.2, inplace=True) + x1

        x5_up = F.interpolate(x5, scale_factor=2, mode="bilinear", align_corners=False)
        x6 = F.leaky_relu(self.conv6(x5_up), 0.2, inplace=True) + x0

        out = F.leaky_relu(self.conv7(x6), 0.2, inplace=True)
        out = F.leaky_relu(self.conv8(out), 0.2, inplace=True)
        return self.conv9(out)


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN Discriminator with Spectral Normalization."""

    def __init__(self, in_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, base_channels, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_channels * 2, base_channels * 4, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_channels * 4, base_channels * 8, 4, 1, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_channels * 8, 1, 4, 1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_generator(cfg: Dict) -> RRDBNet:
    m = cfg["model"]
    return RRDBNet(
        in_channels=m["in_channels"],
        out_channels=m["out_channels"],
        num_features=m["num_features"],
        num_rrdb=m["num_rrdb"],
        growth_channels=m["growth_channels"],
    )


def build_discriminator(cfg: Dict) -> nn.Module:
    m = cfg["model"]
    dtype = m.get("discriminator_type", "unet").lower()
    if dtype == "unet":
        return UNetDiscriminatorSN(
            in_channels=m["in_channels"],
            base_channels=m.get("disc_base_channels", 64),
        )
    if dtype == "patchgan":
        return PatchGANDiscriminator(
            in_channels=m["in_channels"],
            base_channels=m.get("disc_base_channels", 64),
        )
    raise ValueError(f"Unknown discriminator_type: {dtype}. Choose 'unet' or 'patchgan'.")


# ---------------------------------------------------------------------------
# Losses: VGG19 Perceptual Loss + Relativistic Average GAN (RaGAN) Loss
# ---------------------------------------------------------------------------
class VGGPerceptualLoss(nn.Module):
    """Multi-scale VGG19 feature L1 loss (pre-activation layers as in ESRGAN)."""

    def __init__(self) -> None:
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features
        # Layers: conv1_2 (2), conv2_2 (7), conv3_4 (16), conv4_4 (25), conv5_4 (34)
        self.slice_indices = [2, 7, 16, 25, 34]
        self.layer_weights = [0.1, 0.1, 1.0, 1.0, 1.0]
        self.vgg = nn.ModuleList(list(vgg.children())[:35]).eval()
        for p in self.vgg.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _extract(self, x: torch.Tensor) -> List[torch.Tensor]:
        x_norm = (x - self.mean) / self.std
        feats: List[torch.Tensor] = []
        h = x_norm
        for idx, layer in enumerate(self.vgg):
            h = layer(h)
            if idx in self.slice_indices:
                feats.append(h)
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_feats = self._extract(pred)
        with torch.no_grad():
            target_feats = self._extract(target)

        loss = pred.new_tensor(0.0)
        for w, pf, tf in zip(self.layer_weights, pred_feats, target_feats):
            loss = loss + w * F.l1_loss(pf, tf)
        return loss


class RelativisticGANLoss(nn.Module):
    """Relativistic Average GAN (RaGAN) loss with BCEWithLogitsLoss."""

    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def discriminator_loss(
        self, real_logits: torch.Tensor, fake_logits: torch.Tensor
    ) -> torch.Tensor:
        real_mean = real_logits.mean(dim=[0, 2, 3], keepdim=True)
        fake_mean = fake_logits.mean(dim=[0, 2, 3], keepdim=True)
        loss_real = self.bce(real_logits - fake_mean, torch.ones_like(real_logits))
        loss_fake = self.bce(fake_logits - real_mean, torch.zeros_like(fake_logits))
        return 0.5 * (loss_real + loss_fake)

    def generator_loss(
        self, real_logits: torch.Tensor, fake_logits: torch.Tensor
    ) -> torch.Tensor:
        real_mean = real_logits.mean(dim=[0, 2, 3], keepdim=True)
        fake_mean = fake_logits.mean(dim=[0, 2, 3], keepdim=True)
        loss_real = self.bce(real_logits - fake_mean, torch.zeros_like(real_logits))
        loss_fake = self.bce(fake_logits - real_mean, torch.ones_like(fake_logits))
        return 0.5 * (loss_real + loss_fake)
