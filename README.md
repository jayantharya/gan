# GAN-Based 4x Image Enhancement System (PyTorch)

An end-to-end ESRGAN-style 4x image restoration system (super-resolution, denoising, deblurring, and JPEG artifact removal) with Phase 1 (**Full image** on DIV2K) and Phase 2 (**Face** fine-tuning on 256×256 FFHQ), statistically honest evaluation, tiled inference, and a Gradio comparison UI.

## Assumptions
1. **Scale factor**: Fixed 4× upscaling (`scale: 4`) via two 2× nearest-neighbor + convolution stages in `RRDBNet`.
2. **Synthetic degradation**: Because real-world LR/HR pairs are unavailable for arbitrary degradations, LR images are synthesized on-the-fly from HR images using random Gaussian blur, bicubic downscaling, additive Gaussian noise, and JPEG compression.
3. **Held-out test integrity**: DIV2K validation (100 images) is deterministically split 50/50 into `val` (50 images, used for checkpoint selection) and `test` (50 images, untouched until `evaluate.py`).
4. **Hardware**: `configs/low_compute_t4.yaml` is tuned for a 16 GB T4 GPU (Colab/Kaggle free tier) using `64×64` LR crops (`256×256` HR), `num_rrdb: 12`, `batch_size: 4`, and AMP mixed precision. `configs/default.yaml` uses `128×128` LR crops (`512×512` HR) and `num_rrdb: 23` for ≥24 GB VRAM GPUs.

## Project Structure
```text
gan_image_enhancer/
├── configs/
│   ├── default.yaml           # Full-scale config (128px LR crops, 23 RRDB blocks)
│   └── low_compute_t4.yaml    # Colab/Kaggle T4 16GB config (64px LR crops, 12 RRDB blocks)
├── download_data.py           # kagglehub download, disk check, folder tree, split manifests
├── dataset.py                 # Synthetic degradation + paired LR/HR crops & augmentations
├── model.py                   # RRDBNet generator, U-Net/PatchGAN discriminators, VGG + RaGAN losses
├── train.py                   # 2-stage training (L1 pretrain -> GAN fine-tune), AMP, TensorBoard
├── evaluate.py                # Held-out test FID, PSNR, SSIM, LPIPS, NIQE, BRISQUE + bar chart
├── infer.py                   # Tiled 4x inference with overlap blending
├── app.py                     # Gradio UI with before/after slider, metrics table, chart & download
├── requirements.txt
└── README.md
```

## Step-by-Step Run Commands

### Local Machine
```bash
# 1. Create environment & install dependencies
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configure Kaggle credentials & optional custom cache location
export KAGGLE_USERNAME="your_kaggle_username"
export KAGGLE_KEY="your_kaggle_api_key"
export KAGGLEHUB_CACHE="/path/to/large_disk/kagglehub_cache"  # needs >= 12 GB free

# 3. Download DIV2K & build train/val/test manifests (Phase 1)
python download_data.py --phase 1

# 4. Train Phase 1 (Full image) — use low_compute_t4.yaml for 16 GB GPUs
python train.py --config configs/low_compute_t4.yaml --mode full
# (Optional) Resume interrupted training:
# python train.py --config configs/low_compute_t4.yaml --mode full --resume checkpoints/full_t4/latest.pt

# 5. Monitor training in TensorBoard
tensorboard --logdir runs/

# 6. Evaluate once on the held-out test split
python evaluate.py --config configs/low_compute_t4.yaml --checkpoint checkpoints/full_t4/best_val.pt

# 7. (Optional Phase 2) Set FFHQ_HANDLE in download_data.py, download, and fine-tune Face mode
python download_data.py --phase 2
python train.py --config configs/low_compute_t4.yaml --mode face --pretrained-g checkpoints/full_t4/best_val.pt

# 8. Launch Gradio UI
python app.py --config configs/low_compute_t4.yaml \
  --full-ckpt checkpoints/full_t4/best_val.pt \
  --face-ckpt checkpoints/face_t4/best_val.pt
```

### Google Colab (Free T4 GPU)
```python
# Cell 1: Install dependencies & set Kaggle credentials
!pip install -q -r requirements.txt
import os
os.environ["KAGGLE_USERNAME"] = "your_kaggle_username"
os.environ["KAGGLE_KEY"] = "your_kaggle_api_key"
# Optional: store dataset in Google Drive so it persists across sessions
# os.environ["KAGGLEHUB_CACHE"] = "/content/drive/MyDrive/kagglehub_cache"

# Cell 2: Download DIV2K
!python download_data.py --phase 1

# Cell 3: Train with T4 low-compute config
!python train.py --config configs/low_compute_t4.yaml --mode full

# Cell 4: Evaluate on held-out test set
!python evaluate.py --config configs/low_compute_t4.yaml --checkpoint checkpoints/full_t4/best_val.pt

# Cell 5: Launch Gradio with public share URL
!python app.py --config configs/low_compute_t4.yaml --full-ckpt checkpoints/full_t4/best_val.pt --share
```

## Expected Results
- **Stage 1 (L1 pretrain)**: Produces clean, smooth reconstructions with high PSNR (~26–28 dB on synthetic degraded DIV2K) and SSIM (~0.78–0.83), but slightly soft textures.
- **Stage 2 (GAN fine-tune)**: Trades a small amount of PSNR (~0.5–1.5 dB) for substantially sharper high-frequency textures, lower **LPIPS** (better perceptual similarity), lower **NIQE / BRISQUE** (more natural image statistics), and lower **Test FID** compared to the bicubic-upscaled degraded baseline.

## Known Limitations
1. **Per-image FID validity**: FID measures the Fréchet distance between two distributions of Inception features. A single image does not form a distribution, so per-image FID is statistically invalid; `evaluate.py` computes true FID across the full held-out test set, while `app.py` offers an optional patch-based FID clearly labeled as an approximation.
2. **Domain gap**: If real-world uploads have degradations outside the synthetic pipeline (e.g., severe motion blur, heavy rain, or extreme low-light noise), restoration quality may drop.
3. **Hallucinated details**: Adversarial training can invent plausible micro-textures (e.g., foliage, hair, text-like strokes) that were not present in the original low-resolution input.
