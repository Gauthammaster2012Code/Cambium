"""Create labeled hard-example augmentations without using PlantDoc TEST images.

The weakness profiler is used only as a signal for which *training classes*
need extra coverage. Source pixels are selected exclusively from data/merged,
which is the ImageFolder training corpus. PlantDoc TEST paths are rejected.
Each output folder is its canonical class label, so the result can be merged
or passed as a second ImageFolder root by a training job.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image
from PIL import ImageEnhance


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def augment(image: Image.Image, rng: random.Random) -> Image.Image:
    """Small PIL-only augmentations that preserve disease labels."""
    width, height = image.size
    scale = rng.uniform(0.70, 1.0)
    crop_w, crop_h = max(1, int(width * scale)), max(1, int(height * scale))
    left = rng.randint(0, max(0, width - crop_w))
    top = rng.randint(0, max(0, height - crop_h))
    image = image.crop((left, top, left + crop_w, top + crop_h)).resize((224, 224), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.25:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.80, 1.20))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.80, 1.20))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.80, 1.20))
    return image.rotate(rng.uniform(-12, 12), resample=Image.Resampling.BILINEAR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="edm/test_suite/weakness_profile.json")
    ap.add_argument("--predictions", default="edm/test_suite/plantdoc_review/plantdoc_predictions.csv")
    ap.add_argument("--training-dir", default="data/merged")
    ap.add_argument("--output-dir", default="data/augmented_hard")
    ap.add_argument("--per-class", type=int, default=24)
    ap.add_argument("--per-pattern", type=int, default=4,
                    help="Additional augmentations per observed true→predicted failure pattern.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    root = Path.cwd().resolve()
    training = (root / args.training_dir).resolve()
    output = (root / args.output_dir).resolve()
    forbidden = (root / "data/raw/PlantDoc/TEST").resolve()
    if training == forbidden or forbidden in training.parents:
        raise SystemExit("Refusing to use PlantDoc TEST as a training source")

    profile = load_json((root / args.profile).resolve())
    patterns = profile.get("patterns", [])
    # Include every true class represented in a failure, with pair metadata
    # retained in the manifest for auditability.
    classes = sorted({p["true_label"] for p in patterns if p.get("true_label")})
    metadata = {c: [] for c in classes}
    for p in patterns:
        if p.get("true_label") in metadata:
            metadata[p["true_label"]].append({
                "predicted": p.get("predicted"),
                "cause": p.get("cause"),
                "count": p.get("count", 0),
                "examples": p.get("example_images", []),
            })

    manifest = []
    for label in classes:
        class_dir = training / label
        sources = [p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        sources = [p for p in sources if forbidden not in p.resolve().parents]
        if not sources:
            print(f"[augment] warning: no training images for {label}")
            continue
        out_class = output / label
        out_class.mkdir(parents=True, exist_ok=True)
        # Keep a class floor, then oversample each observed confusion pair.
        pattern_jobs = []
        for pattern in metadata[label]:
            repeat = max(1, int(pattern.get("count", 1))) * args.per_pattern
            pattern_jobs.extend([pattern] * repeat)
        jobs = [None] * args.per_class + pattern_jobs
        for i, pattern in enumerate(jobs):
            source = rng.choice(sources)
            with Image.open(source).convert("RGB") as image:
                generated = augment(image, rng)
            pair_tag = "class" if pattern is None else f"to_{pattern.get('predicted', 'unknown')}"
            dest = out_class / f"hard_{i:04d}_{pair_tag}_{source.stem}.jpg"
            generated.save(dest, quality=95)
            manifest.append({
                "output": str(dest.relative_to(root)),
                "label": label,
                "source": str(source.relative_to(root)),
                "source_split": "merged_training",
                "failure_pattern": pattern,
            })

    manifest_path = output / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"seed": args.seed, "items": manifest}, indent=2), encoding="utf-8")
    print(f"[augment] classes={len(classes)} samples={len(manifest)} output={output}")
    print(f"[augment] manifest={manifest_path}")


if __name__ == "__main__":
    main()
