"""
train.py

Two-stage ESRGAN training pipeline:
  Stage 1: Pretrain Generator with L1 loss only.
  Stage 2: Fine-tune Generator + Discriminator with L1 + VGG Perceptual + RaGAN loss.

Features:
  - YAML configuration (default & low_compute_t4)
  - Mixed precision (torch.amp)
  - Checkpointing (latest.pt, best_val.pt, periodic) + --resume support
  - TensorBoard logging (losses, validation PSNR/SSIM, visual grids)
  - Supports Phase 1 (--mode full) and Phase 2 (--mode face)

Usage:
  python train.py --config configs/low_compute_t4.yaml --mode full
  python train.py --config configs/low_compute_t4.yaml --mode face --pretrained-g checkpoints/full_t4/best_val.pt
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
from tqdm import tqdm

from dataset import RestorationDataset
from model import (
    RelativisticGANLoss,
    VGGPerceptualLoss,
    build_discriminator,
    build_generator,
)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_batch_psnr_ssim(
    pred: torch.Tensor, target: torch.Tensor
) -> Tuple[float, float]:
    pred_np = pred.detach().cpu().clamp(0.0, 1.0).numpy()
    targ_np = target.detach().cpu().clamp(0.0, 1.0).numpy()
    psnrs, ssims = [], []
    for i in range(pred_np.shape[0]):
        p = np.transpose(pred_np[i], (1, 2, 0))
        t = np.transpose(targ_np[i], (1, 2, 0))
        psnrs.append(calc_psnr(t, p, data_range=1.0))
        ssims.append(calc_ssim(t, p, data_range=1.0, channel_axis=2))
    return float(np.mean(psnrs)), float(np.mean(ssims))


@torch.no_grad()
def validate(
    generator: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    writer: SummaryWriter,
    global_step: int,
) -> Tuple[float, float]:
    generator.eval()
    total_psnr, total_ssim, count = 0.0, 0.0, 0
    sample_lr, sample_sr, sample_hr = None, None, None

    for batch in val_loader:
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            sr = generator(lr)
        psnr, ssim = compute_batch_psnr_ssim(sr.float(), hr.float())
        bs = lr.size(0)
        total_psnr += psnr * bs
        total_ssim += ssim * bs
        count += bs

        if sample_lr is None:
            sample_lr = torch.nn.functional.interpolate(
                lr[:4].cpu(), size=hr.shape[-2:], mode="bicubic", align_corners=False
            ).clamp(0, 1)
            sample_sr = sr[:4].float().cpu().clamp(0, 1)
            sample_hr = hr[:4].cpu().clamp(0, 1)

    mean_psnr = total_psnr / max(1, count)
    mean_ssim = total_ssim / max(1, count)

    writer.add_scalar("val/psnr", mean_psnr, global_step)
    writer.add_scalar("val/ssim", mean_ssim, global_step)

    if sample_lr is not None:
        grid = make_grid(torch.cat([sample_lr, sample_sr, sample_hr], dim=0), nrow=4)
        writer.add_image("val/lr_bicubic__sr__hr", grid, global_step)

    generator.train()
    return mean_psnr, mean_ssim


def save_checkpoint(
    path: Path,
    generator: nn.Module,
    discriminator: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    stage: str,
    epoch: int,
    global_step: int,
    best_psnr: float,
    cfg: Dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "scaler": scaler.state_dict(),
            "stage": stage,
            "epoch": epoch,
            "global_step": global_step,
            "best_psnr": best_psnr,
            "config": cfg,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ESRGAN image enhancement system.")
    parser.add_argument("--config", type=str, default="configs/low_compute_t4.yaml")
    parser.add_argument("--mode", type=str, choices=["full", "face"], default="full")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume")
    parser.add_argument(
        "--pretrained-g",
        type=str,
        default="",
        help="Optional generator weights (e.g., Phase 1 checkpoint for Phase 2 face fine-tuning)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device} | Mode: {args.mode} | Config: {args.config}")

    # Select mode-specific parameters
    if args.mode == "full":
        manifest_path = cfg["data"]["manifest_path"]
        lr_crop_size = cfg["data"]["lr_crop_size"]
        tcfg = cfg["training"]
    else:
        manifest_path = cfg["data"]["face_manifest_path"]
        fcfg = cfg["face_finetune"]
        lr_crop_size = fcfg.get("lr_crop_size", cfg["data"]["lr_crop_size"])
        tcfg = {**cfg["training"], **fcfg}

    scale = cfg["data"]["scale"]
    use_amp = bool(tcfg.get("use_amp", True)) and device.type == "cuda"
    ckpt_dir = Path(tcfg["checkpoint_dir"])
    log_dir = Path(tcfg["log_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RestorationDataset(manifest_path, split="train", lr_crop_size=lr_crop_size, scale=scale)
    val_ds = RestorationDataset(manifest_path, split="val", lr_crop_size=lr_crop_size, scale=scale)

    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg["batch_size"],
        shuffle=True,
        num_workers=tcfg["num_workers"],
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, tcfg["batch_size"] // 2),
        shuffle=False,
        num_workers=tcfg["num_workers"],
        pin_memory=(device.type == "cuda"),
    )

    generator = build_generator(cfg).to(device)
    discriminator = build_discriminator(cfg).to(device)
    l1_loss_fn = nn.L1Loss().to(device)
    vgg_loss_fn = VGGPerceptualLoss().to(device)
    gan_loss_fn = RelativisticGANLoss().to(device)

    betas = tuple(tcfg.get("betas", [0.9, 0.99]))
    opt_g = torch.optim.Adam(generator.parameters(), lr=tcfg["lr_g_pretrain"], betas=betas)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=tcfg["lr_d_gan"], betas=betas)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_stage = "pretrain" if tcfg["pretrain_epochs"] > 0 else "gan"
    start_epoch = 0
    global_step = 0
    best_psnr = -1.0

    if args.pretrained_g:
        state = torch.load(args.pretrained_g, map_location=device)
        g_weights = state["generator"] if "generator" in state else state
        generator.load_state_dict(g_weights)
        print(f"[Train] Loaded pretrained generator weights from {args.pretrained_g}")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        generator.load_state_dict(ckpt["generator"])
        discriminator.load_state_dict(ckpt["discriminator"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        scaler.load_state_dict(ckpt["scaler"])
        start_stage = ckpt["stage"]
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_psnr = ckpt.get("best_psnr", -1.0)
        print(f"[Train] Resumed from {args.resume} (stage={start_stage}, epoch={start_epoch})")

    writer = SummaryWriter(log_dir=str(log_dir))
    weights = tcfg["loss_weights"]
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    # ------------------------------------------------------------------
    # Stage 1: L1-only Generator Pretraining
    # ------------------------------------------------------------------
    if start_stage == "pretrain" and tcfg["pretrain_epochs"] > 0:
        print(f"\n=== Stage 1: L1 Pretraining ({tcfg['pretrain_epochs']} epochs) ===")
        for epoch in range(start_epoch, tcfg["pretrain_epochs"]):
            generator.train()
            pbar = tqdm(train_loader, desc=f"[Pretrain {epoch+1}/{tcfg['pretrain_epochs']}]")
            for batch in pbar:
                lr = batch["lr"].to(device, non_blocking=True)
                hr = batch["hr"].to(device, non_blocking=True)

                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    sr = generator(lr)
                    loss_l1 = l1_loss_fn(sr, hr)

                scaler.scale(loss_l1).backward()
                scaler.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
                scaler.step(opt_g)
                scaler.update()

                if global_step % tcfg["log_every_steps"] == 0:
                    writer.add_scalar("pretrain/l1_loss", loss_l1.item(), global_step)
                pbar.set_postfix({"l1": f"{loss_l1.item():.4f}"})
                global_step += 1

            psnr, ssim = validate(generator, val_loader, device, use_amp, writer, global_step)
            print(f"  -> Val PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")
            if psnr > best_psnr:
                best_psnr = psnr
                save_checkpoint(
                    ckpt_dir / "best_val.pt",
                    generator, discriminator, opt_g, opt_d, scaler,
                    "pretrain", epoch, global_step, best_psnr, cfg,
                )
            save_checkpoint(
                ckpt_dir / "latest.pt",
                generator, discriminator, opt_g, opt_d, scaler,
                "pretrain", epoch, global_step, best_psnr, cfg,
            )

        start_epoch = 0  # Reset epoch counter for Stage 2

    # ------------------------------------------------------------------
    # Stage 2: Full GAN Fine-tuning (L1 + VGG Perceptual + RaGAN)
    # ------------------------------------------------------------------
    for pg in opt_g.param_groups:
        pg["lr"] = tcfg["lr_g_gan"]

    print(f"\n=== Stage 2: Full GAN Fine-tuning ({tcfg['gan_epochs']} epochs) ===")
    for epoch in range(start_epoch, tcfg["gan_epochs"]):
        generator.train()
        discriminator.train()
        pbar = tqdm(train_loader, desc=f"[GAN {epoch+1}/{tcfg['gan_epochs']}]")
        for batch in pbar:
            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)

            # 1) Update Discriminator
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                with torch.no_grad():
                    sr_detached = generator(lr)
                real_logits = discriminator(hr)
                fake_logits = discriminator(sr_detached)
                loss_d = gan_loss_fn.discriminator_loss(real_logits, fake_logits)

            scaler.scale(loss_d).backward()
            scaler.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
            scaler.step(opt_d)

            # 2) Update Generator
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                sr = generator(lr)
                loss_l1 = l1_loss_fn(sr, hr)
                loss_vgg = vgg_loss_fn(sr, hr)
                real_logits_g = discriminator(hr).detach()
                fake_logits_g = discriminator(sr)
                loss_adv = gan_loss_fn.generator_loss(real_logits_g, fake_logits_g)

                loss_g = (
                    weights["l1"] * loss_l1
                    + weights["perceptual"] * loss_vgg
                    + weights["adversarial"] * loss_adv
                )

            scaler.scale(loss_g).backward()
            scaler.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
            scaler.step(opt_g)
            scaler.update()

            if global_step % tcfg["log_every_steps"] == 0:
                writer.add_scalar("gan/loss_d", loss_d.item(), global_step)
                writer.add_scalar("gan/loss_g", loss_g.item(), global_step)
                writer.add_scalar("gan/loss_l1", loss_l1.item(), global_step)
                writer.add_scalar("gan/loss_vgg", loss_vgg.item(), global_step)
                writer.add_scalar("gan/loss_adv", loss_adv.item(), global_step)

            pbar.set_postfix({"g": f"{loss_g.item():.3f}", "d": f"{loss_d.item():.3f}"})
            global_step += 1

        psnr, ssim = validate(generator, val_loader, device, use_amp, writer, global_step)
        print(f"  -> Val PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")

        if psnr > best_psnr:
            best_psnr = psnr
            save_checkpoint(
                ckpt_dir / "best_val.pt",
                generator, discriminator, opt_g, opt_d, scaler,
                "gan", epoch, global_step, best_psnr, cfg,
            )
        save_checkpoint(
            ckpt_dir / "latest.pt",
            generator, discriminator, opt_g, opt_d, scaler,
            "gan", epoch, global_step, best_psnr, cfg,
        )
        if (epoch + 1) % tcfg["save_every_epochs"] == 0:
            save_checkpoint(
                ckpt_dir / f"epoch_{epoch+1:03d}.pt",
                generator, discriminator, opt_g, opt_d, scaler,
                "gan", epoch, global_step, best_psnr, cfg,
            )

    writer.close()
    print(f"\n[Train] Complete. Best Val PSNR: {best_psnr:.2f} dB. Checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    main()
