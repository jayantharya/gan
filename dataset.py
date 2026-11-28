"""
dataset.py

Paired LR/HR dataset with realistic synthetic degradation (random Gaussian blur,
additive Gaussian noise, bicubic downsampling, JPEG compression), random
128x128 LR / 512x512 HR crops (configurable via YAML), and flip/rotate augmentation.
"""

import io
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def apply_synthetic_degradation(
    hr_rgb: np.ndarray,
    scale: int = 4,
    rng: Optional[random.Random] = None,
    np_rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Degrade an HR uint8 RGB image (H, W, 3) into a synthetic LR uint8 RGB image
    of size (H // scale, W // scale, 3) using:
      1. Random isotropic/anisotropic Gaussian blur
      2. Bicubic downscale by `scale`
      3. Random additive Gaussian noise
      4. Random JPEG compression artifacts
    """
    if rng is None:
        rng = random.Random()
    if np_rng is None:
        np_rng = np.random.default_rng()

    img = hr_rgb.astype(np.float32) / 255.0

    # 1. Random Gaussian blur (75% probability)
    if rng.random() < 0.75:
        ksize = rng.choice([3, 5, 7, 9])
        sigma_x = rng.uniform(0.3, 2.2)
        sigma_y = rng.uniform(0.3, 2.2) if rng.random() < 0.5 else sigma_x
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma_x, sigmaY=sigma_y)

    # 2. Bicubic downscale
    h, w = img.shape[:2]
    lr_h, lr_w = max(1, h // scale), max(1, w // scale)
    img = cv2.resize(img, (lr_w, lr_h), interpolation=cv2.INTER_CUBIC)

    # 3. Additive Gaussian noise (75% probability)
    if rng.random() < 0.75:
        sigma = rng.uniform(0.005, 0.035)
        noise = np_rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img = np.clip(img + noise, 0.0, 1.0)

    # 4. JPEG compression artifacts (80% probability)
    lr_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    if rng.random() < 0.80:
        quality = rng.randint(35, 92)
        pil_img = Image.fromarray(lr_uint8)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        lr_uint8 = np.array(Image.open(buf).convert("RGB"))

    return lr_uint8


def random_augment_pair(
    lr_img: np.ndarray, hr_img: np.ndarray, rng: random.Random
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply identical random horizontal flip, vertical flip, and 90-degree rotations."""
    if rng.random() < 0.5:
        lr_img = np.fliplr(lr_img)
        hr_img = np.fliplr(hr_img)
    if rng.random() < 0.5:
        lr_img = np.flipud(lr_img)
        hr_img = np.flipud(hr_img)
    k = rng.randint(0, 3)
    if k > 0:
        lr_img = np.rot90(lr_img, k)
        hr_img = np.rot90(hr_img, k)
    return np.ascontiguousarray(lr_img), np.ascontiguousarray(hr_img)


def to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """Convert HWC uint8 RGB [0, 255] to CHW float32 tensor [0, 1]."""
    return torch.from_numpy(img_uint8.transpose(2, 0, 1)).float() / 255.0


class RestorationDataset(Dataset):
    """
    Dataset reading HR image paths from a split manifest JSON.
    - split='train': random HR crop -> synthetic LR -> random flip/rotate augmentation.
    - split='val'|'test': deterministic degradation (seeded per index) for reproducible metrics.
    """

    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        lr_crop_size: int = 128,
        scale: int = 4,
        deterministic_eval_seed: int = 42,
    ) -> None:
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest: Dict[str, List[str]] = json.load(f)

        self.image_paths = manifest[split]
        if not self.image_paths:
            raise ValueError(f"Split '{split}' in {manifest_path} is empty.")

        self.split = split
        self.lr_crop_size = lr_crop_size
        self.scale = scale
        self.hr_crop_size = lr_crop_size * scale
        self.deterministic_eval_seed = deterministic_eval_seed

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_rgb(self, path: str) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        return np.array(img)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        hr_full = self._load_rgb(self.image_paths[idx])
        h, w = hr_full.shape[:2]

        if self.split == "train":
            rng = random.Random()
            np_rng = np.random.default_rng()
            # Pad if image is smaller than hr_crop_size (e.g., 256x256 FFHQ with 128 LR crop)
            pad_h = max(0, self.hr_crop_size - h)
            pad_w = max(0, self.hr_crop_size - w)
            if pad_h > 0 or pad_w > 0:
                hr_full = cv2.copyMakeBorder(
                    hr_full, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_REFLECT_101
                )
                h, w = hr_full.shape[:2]

            top = rng.randint(0, h - self.hr_crop_size)
            left = rng.randint(0, w - self.hr_crop_size)
            hr_crop = hr_full[top : top + self.hr_crop_size, left : left + self.hr_crop_size]
            lr_crop = apply_synthetic_degradation(hr_crop, scale=self.scale, rng=rng, np_rng=np_rng)
            lr_crop, hr_crop = random_augment_pair(lr_crop, hr_crop, rng)
        else:
            # Deterministic center-crop or full divisible-by-scale image for val/test
            rng = random.Random(self.deterministic_eval_seed + idx)
            np_rng = np.random.default_rng(self.deterministic_eval_seed + idx)
            if self.split == "val":
                # Use a fixed-size center crop in val for fast, uniform batching
                eval_hr_size = min(self.hr_crop_size, h - (h % self.scale), w - (w % self.scale))
                eval_hr_size = (eval_hr_size // self.scale) * self.scale
                top = (h - eval_hr_size) // 2
                left = (w - eval_hr_size) // 2
                hr_crop = hr_full[top : top + eval_hr_size, left : left + eval_hr_size]
            else:
                # Test split: evaluate on full image (cropped slightly to be divisible by scale)
                new_h = (h // self.scale) * self.scale
                new_w = (w // self.scale) * self.scale
                hr_crop = hr_full[:new_h, :new_w]

            lr_crop = apply_synthetic_degradation(hr_crop, scale=self.scale, rng=rng, np_rng=np_rng)

        return {
            "lr": to_tensor(lr_crop),
            "hr": to_tensor(hr_crop),
            "filename": Path(self.image_paths[idx]).name,
        }
