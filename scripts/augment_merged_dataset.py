
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------------------------------------------------------------------
# Augmentation building blocks
# ---------------------------------------------------------------------------

def build_geometric_color_transform(img_size: int) -> transforms.Compose:
    """Random crop + resize + flip + lighting/color jitter. Applied to every
    generated image, on top of whichever mix strategy (or none) is chosen."""
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),
        transforms.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.3, hue=0.04),
    ])


def apply_mixup(img_a: Image.Image, img_b: Image.Image, img_size: int) -> Image.Image:
    """Pixel-wise alpha blend of two same-class images. alpha drawn from a
    Beta(0.4, 0.4) distribution (standard mixup shape), clipped to keep the
    result closer to img_a than a 50/50 ghost blend."""
    a = np.asarray(img_a.resize((img_size, img_size))).astype(np.float32)
    b = np.asarray(img_b.resize((img_size, img_size))).astype(np.float32)
    lam = float(np.clip(np.random.beta(0.4, 0.4), 0.55, 0.9))
    blended = (lam * a + (1 - lam) * b).astype(np.uint8)
    return Image.fromarray(blended)


def apply_cutmix(img_a: Image.Image, img_b: Image.Image, img_size: int) -> Image.Image:
    """Paste a random rectangular patch from img_b onto img_a. Patch area is
    10-40% of the frame, matching the original CutMix paper's typical range."""
    a = np.asarray(img_a.resize((img_size, img_size))).copy()
    b = np.asarray(img_b.resize((img_size, img_size)))

    area_frac = random.uniform(0.10, 0.40)
    cut_w = int(img_size * (area_frac ** 0.5))
    cut_h = int(img_size * (area_frac ** 0.5))
    cx = random.randint(0, img_size - cut_w)
    cy = random.randint(0, img_size - cut_h)

    a[cy:cy + cut_h, cx:cx + cut_w] = b[cy:cy + cut_h, cx:cx + cut_w]
    return Image.fromarray(a)


# ---------------------------------------------------------------------------
# Per-class augmentation
# ---------------------------------------------------------------------------

def augment_class(
    class_dir: Path,
    output_class_dir: Path,
    multiplier: int,
    img_size: int,
    dry_run: bool,
) -> dict:
    images = sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        return {"originals": 0, "generated": 0}

    geo_color = build_geometric_color_transform(img_size)
    generated = 0

    if not dry_run:
        output_class_dir.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        try:
            base_img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  [warn] could not open {img_path.name}: {e}", file=sys.stderr)
            continue

        for i in range(multiplier):
            strategy = random.random()
            try:
                if strategy < 0.30 and len(images) > 1:
                    # same-class mixup
                    partner_path = random.choice([p for p in images if p != img_path])
                    partner_img = Image.open(partner_path).convert("RGB")
                    out_img = apply_mixup(base_img, partner_img, img_size)
                    out_img = geo_color(out_img)
                    suffix = "mixup"
                elif strategy < 0.60 and len(images) > 1:
                    # same-class cutmix
                    partner_path = random.choice([p for p in images if p != img_path])
                    partner_img = Image.open(partner_path).convert("RGB")
                    out_img = apply_cutmix(base_img, partner_img, img_size)
                    out_img = geo_color(out_img)
                    suffix = "cutmix"
                else:
                    # plain crop + lighting/color jitter only
                    out_img = geo_color(base_img.resize((img_size, img_size)))
                    suffix = "jitter"
            except Exception as e:
                print(f"  [warn] augmentation failed for {img_path.name}: {e}", file=sys.stderr)
                continue

            generated += 1
            if not dry_run:
                out_name = f"{img_path.stem}_aug{i}_{suffix}.jpg"
                out_img.save(output_class_dir / out_name, quality=92)

    return {"originals": len(images), "generated": generated}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(project_root / "data" / "merged"),
                         help="ImageFolder-style source tree (default: data/merged)")
    parser.add_argument("--output-dir", default=str(project_root / "data" / "augmented"),
                         help="Where augmented images are written, mirroring class folders (default: data/augmented)")
    parser.add_argument("--multiplier", type=int, default=3,
                         help="Augmented variants generated per original image (default: 3)")
    parser.add_argument("--img-size", type=int, default=256,
                         help="Output image size, square (default: 256)")
    parser.add_argument("--classes", default=None,
                         help="Comma-separated subset of class folder names to process (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-field-train", action="store_true",
                         help="Allow an explicitly prepared PlantDoc TRAIN/ImageFolder directory; never use this for PlantDoc TEST.")
    parser.add_argument("--dry-run", action="store_true",
                         help="Count what would be generated without writing any files")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    if not data_dir.exists():
        print(f"ERROR: data dir not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    data_dir_lower = str(data_dir).lower().replace("\\", "/")
    is_plantdoc_test = "/plantdoc/test" in data_dir_lower or data_dir_lower.endswith("/plantdoc")
    is_prepared_field_train = "plantdoc_train" in data_dir_lower
    if is_plantdoc_test or ("plantdoc" in data_dir_lower and not (args.allow_field_train and is_prepared_field_train)):
        print("ERROR: refusing to run -- data-dir looks like it points at PlantDoc, "
              "which must stay a clean held-out test set.", file=sys.stderr)
        sys.exit(1)

    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if args.classes:
        wanted = set(c.strip() for c in args.classes.split(","))
        class_dirs = [c for c in class_dirs if c.name in wanted]
        missing = wanted - {c.name for c in class_dirs}
        for m in missing:
            print(f"  [warn] requested class '{m}' not found in {data_dir}", file=sys.stderr)

    if not class_dirs:
        print(f"No class folders found under {data_dir}.", file=sys.stderr)
        sys.exit(1)

    print(f"Data dir:   {data_dir}")
    print(f"Output dir: {output_dir}{' (dry run, nothing will be written)' if args.dry_run else ''}")
    print(f"Classes:    {len(class_dirs)}")
    print(f"Multiplier: {args.multiplier}x per original image")
    print()

    summary = {}
    total_originals = 0
    total_generated = 0

    for class_dir in tqdm(class_dirs, desc="Classes"):
        result = augment_class(
            class_dir=class_dir,
            output_class_dir=output_dir / class_dir.name,
            multiplier=args.multiplier,
            img_size=args.img_size,
            dry_run=args.dry_run,
        )
        summary[class_dir.name] = result
        total_originals += result["originals"]
        total_generated += result["generated"]

    print()
    print("==================== SUMMARY ====================")
    print(f"Original images scanned: {total_originals}")
    print(f"Augmented images {'that would be ' if args.dry_run else ''}generated: {total_generated}")
    print(f"New effective dataset size: {total_originals + total_generated}")
    print("===================================================")

    if not args.dry_run:
        log_path = project_root / "data" / "augmentation_log.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            json.dump({
                "data_dir": str(data_dir),
                "output_dir": str(output_dir),
                "multiplier": args.multiplier,
                "img_size": args.img_size,
                "seed": args.seed,
                "total_originals": total_originals,
                "total_generated": total_generated,
                "per_class": summary,
            }, f, indent=2)
        print(f"\nLog written to {log_path}")
        print(f"Augmented files written under {output_dir} (originals in {data_dir} untouched).")
        print("Point your training config's dataset paths at both data/merged and data/augmented, "
              "or merge them, before training.")


if __name__ == "__main__":
    main()
