"""
download_data.py

Downloads DIV2K (Phase 1) and optional 256x256 FFHQ (Phase 2) via kagglehub,
checks available disk space, prints the directory tree, auto-detects HR train/val
folders, and writes deterministic train / val / test split manifests.

Usage:
  # Optional custom cache location (must be set before importing kagglehub or via CLI):
  export KAGGLEHUB_CACHE=/path/to/large_disk/kagglehub_cache
  export KAGGLE_USERNAME=your_username
  export KAGGLE_KEY=your_api_key

  python download_data.py --phase 1
  python download_data.py --phase 2
"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Phase 2 Face Dataset Handle (256x256 FFHQ on Kaggle — NOT the 97 GB 1024px one)
# Fill in your chosen Kaggle 256x256 FFHQ dataset handle before running --phase 2.
# ---------------------------------------------------------------------------
FFHQ_HANDLE = "YOUR_KAGGLE_FFHQ_256_HANDLE"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def check_disk_space(target_dir: str, required_gb: float = 12.0) -> None:
    """Verify sufficient free disk space before downloading ~8 GB DIV2K archive."""
    os.makedirs(target_dir, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    free_gb = usage.free / (1024 ** 3)
    print(f"[Disk Check] Target cache directory: {target_dir}")
    print(f"[Disk Check] Free space: {free_gb:.2f} GB (recommended >= {required_gb:.1f} GB)")
    if free_gb < required_gb:
        raise RuntimeError(
            f"Insufficient disk space in '{target_dir}': {free_gb:.2f} GB free, "
            f"need at least {required_gb:.1f} GB. Set KAGGLEHUB_CACHE to a larger drive."
        )


def ensure_kaggle_credentials(use_interactive_login: bool = False) -> None:
    """Ensure Kaggle credentials are configured via env vars, kaggle.json, or kagglehub.login()."""
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if has_env:
        print("[Auth] Using KAGGLE_USERNAME and KAGGLE_KEY environment variables.")
        return
    if kaggle_json.exists():
        print(f"[Auth] Using existing credentials at {kaggle_json}.")
        return
    if use_interactive_login:
        import kagglehub
        print("[Auth] Launching interactive kagglehub.login()...")
        kagglehub.login()
        return
    print(
        "[Auth] Warning: KAGGLE_USERNAME / KAGGLE_KEY not set and ~/.kaggle/kaggle.json not found. "
        "Attempting anonymous/cached kagglehub download, or pass --login to authenticate."
    )


def print_folder_tree(root: Path, max_depth: int = 3) -> None:
    """Walk and print the downloaded folder structure with image counts."""
    print(f"\n[Directory Tree] {root}")
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        depth = 0 if str(rel) == "." else len(rel.parts)
        if depth > max_depth:
            dirnames[:] = []
            continue
        img_count = sum(1 for f in filenames if Path(f).suffix.lower() in IMAGE_EXTENSIONS)
        indent = "  " * depth
        label = "." if str(rel) == "." else rel.name
        print(f"{indent}├── {label}/ ({img_count} images, {len(filenames)} total files)")


def list_images(folder: Path) -> List[Path]:
    return sorted(
        [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    )


def autodetect_div2k_hr_folders(root: Path) -> Tuple[Path, Path]:
    """
    Auto-detect DIV2K HR train (~800 images) and HR validation (~100 images) folders
    without hardcoding exact nested paths.
    """
    candidate_dirs: List[Tuple[Path, int]] = []
    for dirpath, _, filenames in os.walk(root):
        p = Path(dirpath)
        imgs = [f for f in filenames if Path(f).suffix.lower() in IMAGE_EXTENSIONS]
        if len(imgs) >= 50:
            candidate_dirs.append((p, len(imgs)))

    train_hr = None
    valid_hr = None

    for p, count in candidate_dirs:
        name_lower = str(p).lower()
        # Exclude LR / bicubic / degraded subfolders
        if any(tok in name_lower for tok in ["lr", "bicubic", "x2", "x3", "x4", "unknown"]):
            if "hr" not in name_lower:
                continue
        if "train" in name_lower and count >= 700:
            train_hr = p
        elif ("valid" in name_lower or "val" in name_lower) and 80 <= count <= 150:
            valid_hr = p

    # Fallback by image count if folder names are non-standard
    if train_hr is None:
        hr_candidates = [p for p, c in candidate_dirs if c >= 700]
        if hr_candidates:
            train_hr = hr_candidates[0]
    if valid_hr is None:
        val_candidates = [p for p, c in candidate_dirs if 80 <= c <= 150 and p != train_hr]
        if val_candidates:
            valid_hr = val_candidates[0]

    if train_hr is None or valid_hr is None:
        raise FileNotFoundError(
            f"Could not auto-detect DIV2K HR train (expected ~800) and valid (~100) folders under {root}. "
            f"Found candidates: {[(str(p), c) for p, c in candidate_dirs]}"
        )

    return train_hr, valid_hr


def build_div2k_manifest(
    train_hr_dir: Path,
    valid_hr_dir: Path,
    output_manifest: Path,
    val_split_ratio: float = 0.5,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Create deterministic train / val / test splits:
    - train: all DIV2K train HR images (800)
    - val & test: 50/50 split of DIV2K valid HR images (50 val, 50 held-out test)
    """
    train_imgs = [str(p.resolve()) for p in list_images(train_hr_dir)]
    valid_imgs = [str(p.resolve()) for p in list_images(valid_hr_dir)]

    rng = random.Random(seed)
    rng.shuffle(valid_imgs)
    split_idx = int(len(valid_imgs) * val_split_ratio)
    val_imgs = sorted(valid_imgs[:split_idx])
    test_imgs = sorted(valid_imgs[split_idx:])

    manifest = {
        "train": train_imgs,
        "val": val_imgs,
        "test": test_imgs,
    }
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\n[Manifest] Saved DIV2K splits to {output_manifest}: "
        f"train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}"
    )
    return manifest


def build_face_manifest(
    face_root: Path,
    output_manifest: Path,
    seed: int = 42,
    train_ratio: float = 0.85,
    val_ratio: float = 0.075,
) -> Dict[str, List[str]]:
    """Split a 256x256 FFHQ folder into train / val / test manifests."""
    all_imgs = [str(p.resolve()) for p in list_images(face_root)]
    if len(all_imgs) < 20:
        raise FileNotFoundError(f"Expected >= 20 face images under {face_root}, found {len(all_imgs)}")

    rng = random.Random(seed)
    rng.shuffle(all_imgs)
    n_train = int(len(all_imgs) * train_ratio)
    n_val = int(len(all_imgs) * val_ratio)

    manifest = {
        "train": sorted(all_imgs[:n_train]),
        "val": sorted(all_imgs[n_train : n_train + n_val]),
        "test": sorted(all_imgs[n_train + n_val :]),
    }
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\n[Manifest] Saved Face splits to {output_manifest}: "
        f"train={len(manifest['train'])}, val={len(manifest['val'])}, test={len(manifest['test'])}"
    )
    return manifest


def download_div2k(cache_dir: str, manifest_path: str, val_split_ratio: float, seed: int, login: bool) -> None:
    if cache_dir:
        os.environ["KAGGLEHUB_CACHE"] = cache_dir
    effective_cache = os.environ.get("KAGGLEHUB_CACHE", str(Path.home() / ".cache" / "kagglehub"))

    check_disk_space(effective_cache, required_gb=12.0)
    ensure_kaggle_credentials(use_interactive_login=login)

    import kagglehub

    # Download latest version (exact method requested)
    path = kagglehub.dataset_download("joe1995/div2k-dataset")
    print("Path to dataset files:", path)

    root = Path(path)
    print_folder_tree(root)
    train_hr, valid_hr = autodetect_div2k_hr_folders(root)
    print(f"\n[Auto-Detected] Train HR: {train_hr}")
    print(f"[Auto-Detected] Valid HR: {valid_hr}")
    build_div2k_manifest(train_hr, valid_hr, Path(manifest_path), val_split_ratio, seed)


def download_ffhq_256(cache_dir: str, manifest_path: str, seed: int, login: bool) -> None:
    if not FFHQ_HANDLE or FFHQ_HANDLE == "YOUR_KAGGLE_FFHQ_256_HANDLE":
        raise ValueError(
            "FFHQ_HANDLE is not set. Edit FFHQ_HANDLE in download_data.py with a 256x256 "
            "FFHQ Kaggle dataset handle (e.g., '<owner>/<dataset-slug>') before running --phase 2."
        )
    if cache_dir:
        os.environ["KAGGLEHUB_CACHE"] = cache_dir
    effective_cache = os.environ.get("KAGGLEHUB_CACHE", str(Path.home() / ".cache" / "kagglehub"))

    check_disk_space(effective_cache, required_gb=5.0)
    ensure_kaggle_credentials(use_interactive_login=login)

    import kagglehub

    path = kagglehub.dataset_download(FFHQ_HANDLE)
    print("Path to face dataset files:", path)

    root = Path(path)
    print_folder_tree(root)
    build_face_manifest(root, Path(manifest_path), seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DIV2K / FFHQ-256 datasets via kagglehub.")
    parser.add_argument("--phase", type=int, choices=[1, 2], default=1, help="1=DIV2K, 2=FFHQ-256")
    parser.add_argument("--cache-dir", type=str, default="", help="Optional KAGGLEHUB_CACHE override")
    parser.add_argument("--manifest", type=str, default="", help="Output JSON manifest path")
    parser.add_argument("--val-split", type=float, default=0.5, help="DIV2K valid -> val/test ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits")
    parser.add_argument("--login", action="store_true", help="Call kagglehub.login() interactively")
    args = parser.parse_args()

    if args.phase == 1:
        manifest = args.manifest or "data/splits_manifest.json"
        download_div2k(args.cache_dir, manifest, args.val_split, args.seed, args.login)
    else:
        manifest = args.manifest or "data/face_splits_manifest.json"
        download_ffhq_256(args.cache_dir, manifest, args.seed, args.login)


if __name__ == "__main__":
    main()
