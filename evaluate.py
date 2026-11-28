"""
evaluate.py

Statistically honest evaluation on the held-out test split:
  1. Model-level FID (pytorch-fid) computed once across all test images:
       - FID(degraded_bicubic vs HR)
       - FID(enhanced vs HR)
  2. Per-image Reference Metrics (Before vs After): PSNR, SSIM, LPIPS
  3. Per-image No-Reference Metrics (Before vs After): NIQE, BRISQUE (via pyiqa)
  4. Quality improvement % for every metric + summary table + before/after bar chart.

Usage:
  python evaluate.py --config configs/low_compute_t4.yaml --checkpoint checkpoints/full_t4/best_val.pt
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List

import lpips
import matplotlib.pyplot as plt
import numpy as np
import pyiqa
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from pytorch_fid.fid_score import compute_statistics_of_path
from pytorch_fid.inception import InceptionV3
from scipy import linalg
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
from tqdm import tqdm

from dataset import RestorationDataset
from infer import enhance_tiled
from model import build_generator


def pct_improvement(before: float, after: float, higher_is_better: bool) -> float:
    denom = abs(before) if abs(before) > 1e-8 else 1e-8
    if higher_is_better:
        return ((after - before) / denom) * 100.0
    return ((before - after) / denom) * 100.0


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def plot_before_after_chart(summary: List[Dict], output_path: Path) -> None:
    names = [row["metric"] for row in summary]
    befores = [row["before"] for row in summary]
    afters = [row["after"] for row in summary]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    rects1 = ax.bar(x - width / 2, befores, width, label="Before (Degraded)", color="#94a3b8")
    rects2 = ax.bar(x + width / 2, afters, width, label="After (Enhanced)", color="#2563eb")

    ax.set_ylabel("Metric Value")
    ax.set_title("Held-Out Test Set: Before vs After Enhancement")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rect in rects1 + rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained ESRGAN model on held-out test split.")
    parser.add_argument("--config", type=str, default="configs/low_compute_t4.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["full", "face"], default="full")
    parser.add_argument("--output-dir", type=str, default="eval_results")
    parser.add_argument("--tile-size", type=int, default=256)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = cfg["data"]["manifest_path"] if args.mode == "full" else cfg["data"]["face_manifest_path"]
    scale = cfg["data"]["scale"]

    test_ds = RestorationDataset(manifest, split="test", lr_crop_size=cfg["data"]["lr_crop_size"], scale=scale)
    generator = build_generator(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    generator.load_state_dict(ckpt["generator"] if "generator" in ckpt else ckpt)
    generator.eval()

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    niqe_fn = pyiqa.create_metric("niqe", device=device)
    brisque_fn = pyiqa.create_metric("brisque", device=device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="fid_eval_"))
    hr_dir, deg_dir, enh_dir = tmp_dir / "hr", tmp_dir / "degraded", tmp_dir / "enhanced"
    hr_dir.mkdir()
    deg_dir.mkdir()
    enh_dir.mkdir()

    metrics_accum = {
        "psnr_before": [], "psnr_after": [],
        "ssim_before": [], "ssim_after": [],
        "lpips_before": [], "lpips_after": [],
        "niqe_before": [], "niqe_after": [],
        "brisque_before": [], "brisque_after": [],
    }

    try:
        for idx in tqdm(range(len(test_ds)), desc="Evaluating held-out test set"):
            item = test_ds[idx]
            lr = item["lr"].unsqueeze(0).to(device)
            hr = item["hr"].unsqueeze(0).to(device)
            fname = f"{idx:04d}.png"

            # Baseline: bicubic upscale of degraded LR to HR dimensions
            deg_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
            enh = enhance_tiled(generator, lr, scale=scale, tile_size=args.tile_size, overlap=16).clamp(0, 1)

            tensor_to_pil(hr[0]).save(hr_dir / fname)
            tensor_to_pil(deg_up[0]).save(deg_dir / fname)
            tensor_to_pil(enh[0]).save(enh_dir / fname)

            hr_np = hr[0].cpu().numpy().transpose(1, 2, 0)
            deg_np = deg_up[0].cpu().numpy().transpose(1, 2, 0)
            enh_np = enh[0].cpu().numpy().transpose(1, 2, 0)

            metrics_accum["psnr_before"].append(calc_psnr(hr_np, deg_np, data_range=1.0))
            metrics_accum["psnr_after"].append(calc_psnr(hr_np, enh_np, data_range=1.0))
            metrics_accum["ssim_before"].append(calc_ssim(hr_np, deg_np, data_range=1.0, channel_axis=2))
            metrics_accum["ssim_after"].append(calc_ssim(hr_np, enh_np, data_range=1.0, channel_axis=2))

            # LPIPS expects [-1, 1]
            lp_deg = lpips_fn(deg_up * 2 - 1, hr * 2 - 1).item()
            lp_enh = lpips_fn(enh * 2 - 1, hr * 2 - 1).item()
            metrics_accum["lpips_before"].append(lp_deg)
            metrics_accum["lpips_after"].append(lp_enh)

            metrics_accum["niqe_before"].append(float(niqe_fn(deg_up).item()))
            metrics_accum["niqe_after"].append(float(niqe_fn(enh).item()))
            metrics_accum["brisque_before"].append(float(brisque_fn(deg_up).item()))
            metrics_accum["brisque_after"].append(float(brisque_fn(enh).item()))

        # Model-level FID computed once over the full held-out test distribution
        dims = 2048
        block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
        inception_model = InceptionV3([block_idx]).to(device).eval()
        m_hr, s_hr = compute_statistics_of_path(str(hr_dir), inception_model, 1, dims, device, 0)
        m_deg, s_deg = compute_statistics_of_path(str(deg_dir), inception_model, 1, dims, device, 0)
        m_enh, s_enh = compute_statistics_of_path(str(enh_dir), inception_model, 1, dims, device, 0)

        def _frechet(mu1, sig1, mu2, sig2):
            diff = mu1 - mu2
            covmean = linalg.sqrtm(sig1.dot(sig2))
            if isinstance(covmean, tuple):
                covmean = covmean[0]
            if np.iscomplexobj(covmean):
                covmean = covmean.real
            return float(diff.dot(diff) + np.trace(sig1 + sig2 - 2.0 * covmean))

        fid_before = max(0.0, _frechet(m_deg, s_deg, m_hr, s_hr))
        fid_after = max(0.0, _frechet(m_enh, s_enh, m_hr, s_hr))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = [
        {"metric": "PSNR (dB) ↑", "before": float(np.mean(metrics_accum["psnr_before"])), "after": float(np.mean(metrics_accum["psnr_after"])), "higher_is_better": True},
        {"metric": "SSIM ↑", "before": float(np.mean(metrics_accum["ssim_before"])), "after": float(np.mean(metrics_accum["ssim_after"])), "higher_is_better": True},
        {"metric": "LPIPS ↓", "before": float(np.mean(metrics_accum["lpips_before"])), "after": float(np.mean(metrics_accum["lpips_after"])), "higher_is_better": False},
        {"metric": "NIQE ↓", "before": float(np.mean(metrics_accum["niqe_before"])), "after": float(np.mean(metrics_accum["niqe_after"])), "higher_is_better": False},
        {"metric": "BRISQUE ↓", "before": float(np.mean(metrics_accum["brisque_before"])), "after": float(np.mean(metrics_accum["brisque_after"])), "higher_is_better": False},
        {"metric": "Test FID ↓", "before": fid_before, "after": fid_after, "higher_is_better": False},
    ]

    for row in summary:
        row["quality_improvement_pct"] = pct_improvement(row["before"], row["after"], row["higher_is_better"])

    print("\n=== Held-Out Test Set Evaluation Summary ===")
    print(f"{'Metric':<15} | {'Before':>10} | {'After':>10} | {'Quality Improvement %':>22}")
    print("-" * 66)
    for r in summary:
        print(f"{r['metric']:<15} | {r['before']:>10.4f} | {r['after']:>10.4f} | {r['quality_improvement_pct']:>+21.2f}%")

    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_before_after_chart(summary, out_dir / "eval_metrics_chart.png")
    print(f"\nSaved JSON summary and bar chart to {out_dir}/")


if __name__ == "__main__":
    main()