"""
app.py

Gradio UI for the GAN Image Enhancement System:
  - Upload an image -> choose "Full image" or "Face" mode -> Enhance
  - Supports both:
      1) Real-world upload (no reference): NIQE & BRISQUE via pyiqa
      2) Clean image benchmark (synthetically degrades upload first): PSNR, SSIM, LPIPS
  - Optional Approximate Patch-Based FID (overlapping patches, Inception features),
    explicitly labeled as an approximation (per-image FID is not statistically valid)
  - Before/After comparison slider, download button, quality improvement % table,
    and before/after bar chart.

Usage:
  python app.py --config configs/low_compute_t4.yaml \
      --full-ckpt checkpoints/full_t4/best_val.pt \
      --face-ckpt checkpoints/face_t4/best_val.pt
"""

import argparse
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import lpips
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyiqa
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from pytorch_fid.inception import InceptionV3
from scipy import linalg
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

from dataset import apply_synthetic_degradation
from infer import enhance_tiled, load_generator_from_checkpoint


def pct_improvement(before: float, after: float, higher_is_better: bool) -> float:
    denom = abs(before) if abs(before) > 1e-8 else 1e-8
    if higher_is_better:
        return ((after - before) / denom) * 100.0
    return ((before - after) / denom) * 100.0


def extract_overlapping_patches(
    img_tensor: torch.Tensor, patch_size: int = 128, stride: int = 64
) -> torch.Tensor:
    """Slice (1, 3, H, W) tensor into (N, 3, patch_size, patch_size) patches."""
    _, c, h, w = img_tensor.shape
    if h < patch_size or w < patch_size:
        img_tensor = F.interpolate(
            img_tensor, size=(max(h, patch_size), max(w, patch_size)), mode="bilinear", align_corners=False
        )
    patches = img_tensor.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
    patches = patches.contiguous().view(c, -1, patch_size, patch_size).permute(1, 0, 2, 3)
    return patches


@torch.no_grad()
def approximate_patch_fid(
    img_a: torch.Tensor,
    img_b: torch.Tensor,
    inception: InceptionV3,
    patch_size: int = 128,
    stride: int = 64,
) -> float:
    """
    Approximate per-image FID using overlapping patches and InceptionV3 pool3 features.
    NOTE: Per-image FID is NOT statistically valid compared to dataset-level FID;
    this is strictly a patch-distribution approximation.
    """
    pa = extract_overlapping_patches(img_a, patch_size, stride)
    pb = extract_overlapping_patches(img_b, patch_size, stride)
    if pa.size(0) < 2 or pb.size(0) < 2:
        return float("nan")

    pa_299 = F.interpolate(pa, size=(299, 299), mode="bilinear", align_corners=False)
    pb_299 = F.interpolate(pb, size=(299, 299), mode="bilinear", align_corners=False)

    fa = inception(pa_299)[0].squeeze(-1).squeeze(-1).cpu().numpy()
    fb = inception(pb_299)[0].squeeze(-1).squeeze(-1).cpu().numpy()

    mu1, sig1 = np.mean(fa, axis=0), np.cov(fa, rowvar=False) + np.eye(fa.shape[1]) * 1e-6
    mu2, sig2 = np.mean(fb, axis=0), np.cov(fb, rowvar=False) + np.eye(fb.shape[1]) * 1e-6

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sig1.dot(sig2))
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff.dot(diff) + np.trace(sig1 + sig2 - 2.0 * covmean))
    return max(0.0, fid)


def make_bar_chart(rows: List[Dict]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    names = [r["Metric"] for r in rows]
    befores = [r["Before"] for r in rows]
    afters = [r["After"] for r in rows]

    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w / 2, befores, w, label="Before", color="#94a3b8")
    b2 = ax.bar(x + w / 2, afters, w, label="After", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Before vs After Enhancement Metrics")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rect in list(b1) + list(b2):
        h = rect.get_height()
        if not np.isnan(h):
            ax.annotate(
                f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.tight_layout()
    return fig


class EnhancementService:
    def __init__(self, config_path: str, full_ckpt: str, face_ckpt: str) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.scale = self.cfg["data"]["scale"]

        self.models: Dict[str, Optional[torch.nn.Module]] = {"Full image": None, "Face": None}
        if full_ckpt and Path(full_ckpt).exists():
            self.models["Full image"], _, _ = load_generator_from_checkpoint(config_path, full_ckpt, self.device)
        if face_ckpt and Path(face_ckpt).exists():
            self.models["Face"], _, _ = load_generator_from_checkpoint(config_path, face_ckpt, self.device)

        self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
        self.niqe_fn = pyiqa.create_metric("niqe", device=self.device)
        self.brisque_fn = pyiqa.create_metric("brisque", device=self.device)
        block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
        self.inception = InceptionV3([block_idx]).to(self.device).eval()

    @torch.no_grad()
    def process(
        self,
        input_image: Image.Image,
        mode: str,
        eval_mode: str,
        compute_patch_fid: bool,
        tile_size: int,
    ) -> Tuple[Tuple[Image.Image, Image.Image], str, pd.DataFrame, plt.Figure]:
        if input_image is None:
            raise gr.Error("Please upload an image first.")

        generator = self.models.get(mode) or self.models.get("Full image")
        if generator is None:
            raise gr.Error(
                f"No checkpoint loaded for '{mode}'. Pass --full-ckpt / --face-ckpt when launching app.py."
            )

        rgb = np.array(input_image.convert("RGB"))
        rows: List[Dict] = []

        if eval_mode.startswith("Clean image"):
            # Reference mode: degrade the clean upload first, then restore it
            h, w = rgb.shape[:2]
            hr_rgb = rgb[: (h // self.scale) * self.scale, : (w // self.scale) * self.scale]
            lr_rgb = apply_synthetic_degradation(hr_rgb, scale=self.scale)

            hr_t = torch.from_numpy(hr_rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device) / 255.0
            lr_t = torch.from_numpy(lr_rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device) / 255.0

            before_t = F.interpolate(lr_t, size=hr_t.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
            after_t = enhance_tiled(generator, lr_t, scale=self.scale, tile_size=int(tile_size), overlap=16)

            hr_np = hr_t[0].cpu().numpy().transpose(1, 2, 0)
            bef_np = before_t[0].cpu().numpy().transpose(1, 2, 0)
            aft_np = after_t[0].cpu().numpy().transpose(1, 2, 0)

            psnr_b = calc_psnr(hr_np, bef_np, data_range=1.0)
            psnr_a = calc_psnr(hr_np, aft_np, data_range=1.0)
            ssim_b = calc_ssim(hr_np, bef_np, data_range=1.0, channel_axis=2)
            ssim_a = calc_ssim(hr_np, aft_np, data_range=1.0, channel_axis=2)
            lpips_b = self.lpips_fn(before_t * 2 - 1, hr_t * 2 - 1).item()
            lpips_a = self.lpips_fn(after_t * 2 - 1, hr_t * 2 - 1).item()

            rows.extend([
                {"Metric": "PSNR (dB) ↑", "Before": round(psnr_b, 3), "After": round(psnr_a, 3), "Quality Improvement %": f"{pct_improvement(psnr_b, psnr_a, True):+.2f}%"},
                {"Metric": "SSIM ↑", "Before": round(ssim_b, 4), "After": round(ssim_a, 4), "Quality Improvement %": f"{pct_improvement(ssim_b, ssim_a, True):+.2f}%"},
                {"Metric": "LPIPS ↓", "Before": round(lpips_b, 4), "After": round(lpips_a, 4), "Quality Improvement %": f"{pct_improvement(lpips_b, lpips_a, False):+.2f}%"},
            ])

            if compute_patch_fid:
                pfid_b = approximate_patch_fid(before_t, hr_t, self.inception)
                pfid_a = approximate_patch_fid(after_t, hr_t, self.inception)
                rows.append({
                    "Metric": "Approx. Patch FID ↓ (not valid FID)",
                    "Before": round(pfid_b, 2),
                    "After": round(pfid_a, 2),
                    "Quality Improvement %": f"{pct_improvement(pfid_b, pfid_a, False):+.2f}%",
                })
        else:
            # No-reference real-world upload
            lr_t = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device) / 255.0
            after_t = enhance_tiled(generator, lr_t, scale=self.scale, tile_size=int(tile_size), overlap=16)
            before_t = F.interpolate(lr_t, size=after_t.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)

            niqe_b = float(self.niqe_fn(before_t).item())
            niqe_a = float(self.niqe_fn(after_t).item())
            brisque_b = float(self.brisque_fn(before_t).item())
            brisque_a = float(self.brisque_fn(after_t).item())

            rows.extend([
                {"Metric": "NIQE ↓", "Before": round(niqe_b, 3), "After": round(niqe_a, 3), "Quality Improvement %": f"{pct_improvement(niqe_b, niqe_a, False):+.2f}%"},
                {"Metric": "BRISQUE ↓", "Before": round(brisque_b, 3), "After": round(brisque_a, 3), "Quality Improvement %": f"{pct_improvement(brisque_b, brisque_a, False):+.2f}%"},
            ])

            if compute_patch_fid:
                pfid_val = approximate_patch_fid(after_t, before_t, self.inception)
                rows.append({
                    "Metric": "Approx. Patch FID vs Bicubic (heuristic)",
                    "Before": 0.0,
                    "After": round(pfid_val, 2),
                    "Quality Improvement %": "N/A (no HR ref)",
                })

        before_pil = Image.fromarray((before_t[0].cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8))
        after_pil = Image.fromarray((after_t[0].cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8))

        tmp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        after_pil.save(tmp_file.name)

        df = pd.DataFrame(rows)
        fig = make_bar_chart(rows)
        return (before_pil, after_pil), tmp_file.name, df, fig


def build_ui(service: EnhancementService) -> gr.Blocks:
    with gr.Blocks(title="ESRGAN Image Enhancement System") as demo:
        gr.Markdown(
            "# ESRGAN 4x Image Enhancement System\n"
            "Upload an image to perform 4x super-resolution, denoising, deblurring, and JPEG artifact removal."
        )
        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(type="pil", label="Upload Image")
                mode = gr.Radio(["Full image", "Face"], value="Full image", label="Enhancement Mode")
                eval_mode = gr.Radio(
                    [
                        "Real-world upload (No-Reference: NIQE, BRISQUE)",
                        "Clean image test (Degrade first -> Reference: PSNR, SSIM, LPIPS)",
                    ],
                    value="Real-world upload (No-Reference: NIQE, BRISQUE)",
                    label="Evaluation Mode",
                )
                patch_fid_chk = gr.Checkbox(
                    value=False,
                    label="Compute Approximate Patch-Based FID (clearly labeled heuristic; true FID requires a full test set)",
                )
                tile_slider = gr.Slider(128, 512, value=256, step=64, label="Tile Size (lower if GPU OOM)")
                run_btn = gr.Button("Enhance Image", variant="primary")
                dl_btn = gr.DownloadButton("Download Enhanced PNG", visible=True)

            with gr.Column(scale=2):
                slider = gr.ImageSlider(label="Before (Bicubic) vs After (ESRGAN 4x)", type="pil")
                metrics_df = gr.Dataframe(label="Quality Metrics & Improvement %", interactive=False)
                metrics_plot = gr.Plot(label="Before vs After Metric Comparison")

        run_btn.click(
            fn=service.process,
            inputs=[in_img, mode, eval_mode, patch_fid_chk, tile_slider],
            outputs=[slider, dl_btn, metrics_df, metrics_plot],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio UI for GAN Image Enhancement.")
    parser.add_argument("--config", type=str, default="configs/low_compute_t4.yaml")
    parser.add_argument("--full-ckpt", type=str, default="checkpoints/full_t4/best_val.pt")
    parser.add_argument("--face-ckpt", type=str, default="checkpoints/face_t4/best_val.pt")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link (useful on Colab)")
    args = parser.parse_args()

    service = EnhancementService(args.config, args.full_ckpt, args.face_ckpt)
    demo = build_ui(service)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()