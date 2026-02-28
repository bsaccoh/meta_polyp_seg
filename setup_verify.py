"""
setup_verify.py
Verify environment setup and data organization before training.
Run this first to check everything is in order.

Usage:
    python setup_verify.py --config configs/config.yaml
"""

import os
import sys
import argparse
import yaml


def check_dependencies():
    """Check all required packages are installed."""
    print("Checking dependencies...")
    required = {
        "torch": "PyTorch",
        "torchvision": "TorchVision",
        "cv2": "OpenCV",
        "albumentations": "Albumentations",
        "numpy": "NumPy",
        "yaml": "PyYAML",
        "matplotlib": "Matplotlib",
    }

    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} — NOT INSTALLED")
            missing.append(name)

    # Check CUDA
    import torch
    if torch.cuda.is_available():
        print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"    GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    else:
        print("  ⚠ CUDA not available — training will be slow on CPU")

    return len(missing) == 0


def check_data(config):
    """Verify dataset directories and file counts."""
    print("\nChecking datasets...")
    data_cfg = config["data"]
    root = data_cfg["root_dir"]

    all_ok = True
    total_images = 0

    for centre in data_cfg["centres"]:
        name = centre["name"]
        img_dir = os.path.join(root, centre["images_dir"])
        mask_dir = os.path.join(root, centre["masks_dir"])

        if not os.path.exists(img_dir):
            print(f"  ✗ {name}: Images directory NOT FOUND → {img_dir}")
            all_ok = False
            continue

        if not os.path.exists(mask_dir):
            print(f"  ✗ {name}: Masks directory NOT FOUND → {mask_dir}")
            all_ok = False
            continue

        n_images = len([f for f in os.listdir(img_dir)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))])
        n_masks = len([f for f in os.listdir(mask_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))])

        if n_images != n_masks:
            print(f"  ⚠ {name}: {n_images} images vs {n_masks} masks (MISMATCH)")
        elif n_images == 0:
            print(f"  ✗ {name}: No images found")
            all_ok = False
        else:
            print(f"  ✓ {name}: {n_images} image-mask pairs")
            total_images += n_images

    print(f"\n  Total images across all centres: {total_images}")

    # Check train/val/test split
    print(f"\n  Train centres: {data_cfg['train_centres']}")
    print(f"  Val centres:   {data_cfg.get('val_centres', [])}")
    print(f"  Test centres:  {data_cfg['test_centres']}")

    return all_ok


def check_model(config):
    """Verify model can be instantiated."""
    print("\nChecking model...")
    try:
        import torch
        from models.meta_seg_model import build_model

        model = build_model(config)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"  ✓ Model created: {config['model']['encoder']} encoder")
        print(f"    Total parameters:     {total_params:>12,}")
        print(f"    Trainable parameters: {trainable_params:>12,}")
        print(f"    ASPP: {config['model']['use_aspp']}")
        print(f"    FAW:  {config['model']['use_faw']}")

        # Test forward pass
        x = torch.randn(2, 3, 352, 352)
        with torch.no_grad():
            output = model(x, deep_supervision=True)
        print(f"    Output shape: {output['pred'].shape}")
        print(f"    Deep supervision outputs: {len(output['deep_preds'])}")
        print(f"  ✓ Forward pass successful")

        return True
    except Exception as e:
        print(f"  ✗ Model error: {e}")
        return False


def estimate_resources(config):
    """Estimate training time and GPU memory requirements."""
    print("\nResource estimates:")

    meta_cfg = config["meta_learning"]
    train_cfg = config["training"]

    # Rough estimates
    batch_mem_gb = 0.5 * meta_cfg["support_size"]  # ~0.5 GB per 8 images at 352x352
    inner_loop_factor = meta_cfg["inner_steps"] * 1.5  # gradients stored
    total_mem_gb = batch_mem_gb * meta_cfg["meta_batch_size"] * inner_loop_factor

    print(f"  Estimated GPU memory: ~{total_mem_gb:.1f} GB")
    print(f"  (Reduce meta_batch_size or support_size if OOM)")
    print(f"  Epochs: {train_cfg['epochs']}")
    print(f"  Inner steps: {meta_cfg['inner_steps']}")
    print(f"  Meta-batch size: {meta_cfg['meta_batch_size']}")

    if total_mem_gb > 24:
        print(f"\n  ⚠ High memory usage expected!")
        print(f"    Suggestions:")
        print(f"    - Use first_order=True (saves ~40% memory)")
        print(f"    - Reduce meta_batch_size to 2")
        print(f"    - Reduce support_size to 4")
        print(f"    - Use mixed precision training")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    print("=" * 60)
    print("  SETUP VERIFICATION")
    print("  Meta-Learning Polyp Segmentation")
    print("=" * 60)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    deps_ok = check_dependencies()
    data_ok = check_data(config)
    model_ok = check_model(config)
    estimate_resources(config)

    print("\n" + "=" * 60)
    if deps_ok and data_ok and model_ok:
        print("  ✓ ALL CHECKS PASSED — Ready to train!")
        print("  Run: python train_meta.py --config configs/config.yaml")
    else:
        print("  ✗ SOME CHECKS FAILED — Please fix issues above")
    print("=" * 60)


if __name__ == "__main__":
    main()
