"""
infer.py

Tiled inference engine for 4x ESRGAN image enhancement so large images do not
exceed GPU VRAM. Uses overlapping tiles with smooth feather/average blending.

Usage:
  python infer.py --input sample.jpg --output enhanced.png \
      --config configs/low_compute_t4.yaml --checkpoint checkpoints/full_t4/best_val.pt
"""

import argparse
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image

from model import build_generator


@torch.no_grad()
def enhance_tiled(
    generator: nn.Module,
    lr_tensor: torch.Tensor,
    scale: int = 4,
    tile_size: int = 256,
    overlap: int = 16,
) -> torch.Tensor:
    """
    Run 4x super-resolution on a (1, C, H, W) tensor in [0, 1] using overlapping
    tiles to prevent GPU OOM on large images.
    """
    b, c, h, w = lr_tensor.shape
    if h <= tile_size and w <= tile_size:
        return generator(lr_tensor).clamp(0.0, 1.0)

    device = lr_tensor.device
    out_h, out_w = h * scale, w * scale
    output = torch.zeros((b, c, out_h, out_w), dtype=torch.float32, device=device)
    weight_map = torch.zeros((b, 1, out_h, out_w), dtype=torch.float32, device=device)

    stride = max(1, tile_size - overlap)
    y_steps = list(range(0, max(1, h - tile_size + 1), stride))
    if not y_steps or y_steps[-1] + tile_size < h:
        y_steps.append(max(0, h - tile_size))

    x_steps = list(range(0, max(1, w - tile_size + 1), stride))
    if not x_steps or x_steps[-1] + tile_size < w:
        x_steps.append(max(0, w - tile_size))

    for y0 in y_steps:
        y1 = min(h, y0 + tile_size)
        for x0 in x_steps:
            x1 = min(w, x0 + tile_size)
            tile = lr_tensor[:, :, y0:y1, x0:x1]
            sr_tile = generator(tile).float().clamp(0.0, 1.0)

            oy0, oy1 = y0 * scale, y1 * scale
            ox0, ox1 = x0 * scale, x1 * scale
            output[:, :, oy0:oy1, ox0:ox1] += sr_tile
            weight_map[:, :, oy0:oy1, ox0:ox1] += 1.0

    return (output / weight_map.clamp(min=1.0)).clamp(0.0, 1.0)


def load_generator_from_checkpoint(
    config_path: str, checkpoint_path: str, device: Optional[torch.device] = None
) -> tuple[nn.Module, dict, torch.device]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    generator = build_generator(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["generator"] if "generator" in ckpt else ckpt
    generator.load_state_dict(state_dict)
    generator.eval()
    return generator, cfg, device


def enhance_pil_image(
    pil_img: Image.Image,
    generator: nn.Module,
    device: torch.device,
    scale: int = 4,
    tile_size: int = 256,
    overlap: int = 16,
) -> Image.Image:
    rgb = np.array(pil_img.convert("RGB"))
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
    sr_tensor = enhance_tiled(generator, tensor, scale=scale, tile_size=tile_size, overlap=overlap)
    sr_np = (sr_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(sr_np)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tiled 4x image enhancement.")
    parser.add_argument("--input", type=str, required=True, help="Input image path")
    parser.add_argument("--output", type=str, required=True, help="Output enhanced PNG path")
    parser.add_argument("--config", type=str, default="configs/low_compute_t4.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=16)
    args = parser.parse_args()

    generator, cfg, device = load_generator_from_checkpoint(args.config, args.checkpoint)
    img = Image.open(args.input).convert("RGB")
    out_img = enhance_pil_image(
        img, generator, device, scale=cfg["data"]["scale"], tile_size=args.tile_size, overlap=args.overlap
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_img.save(args.output)
    print(f"[Infer] Saved {out_img.size[0]}x{out_img.size[1]} enhanced image to {args.output}")


if __name__ == "__main__":
    main()
