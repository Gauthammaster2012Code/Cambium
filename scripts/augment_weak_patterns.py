"""Augment weakness-profile classes using training data only.

The weakness profile identifies true->predicted patterns, but predicted labels
are never used as targets. Sources are restricted to PlantDoc TRAIN and
data/merged. PlantDoc TEST is rejected and never read.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageEnhance

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def augment(image: Image.Image, rng: random.Random, lesion: bool) -> Image.Image:
    w, h = image.size
    scale = rng.uniform(0.82 if lesion else 0.70, 1.0)
    cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
    left, top = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
    image = image.crop((left, top, left + cw, top + ch)).resize((224, 224), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.2:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(.82, 1.18))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(.82, 1.18))
    image = ImageEnhance.Color(image).enhance(rng.uniform(.82, 1.18))
    return image.rotate(rng.uniform(-12, 12), Image.Resampling.BILINEAR)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="edm/test_suite/weakness_profile.json")
    p.add_argument("--plantdoc", default="data/raw/PlantDoc")
    p.add_argument("--merged", default="data/merged")
    p.add_argument("--output", default="data/augmented_weak_patterns")
    p.add_argument("--per-pattern", type=int, default=12)
    p.add_argument("--max-patterns", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    root = Path.cwd().resolve()
    rng = random.Random(args.seed)
    test_dir = (root / args.plantdoc / "TEST").resolve()
    train_dir = (root / args.plantdoc / "TRAIN").resolve()
    merged_dir = (root / args.merged).resolve()
    if test_dir == merged_dir or test_dir in merged_dir.parents:
        raise SystemExit("Refusing to use PlantDoc TEST as a source")

    profile = json.loads((root / args.profile).read_text(encoding="utf-8"))
    patterns = [x for x in profile.get("patterns", []) if x.get("true_label")]
    patterns.sort(key=lambda x: float(x.get("priority", 0)), reverse=True)
    patterns = patterns[:args.max_patterns]

    aliases = {
        "Tomato leaf bacterial spot": "tomato_bacterial_spot",
        "Tomato Septoria leaf spot": "tomato_septoria_leaf_spot",
        "Tomato Early blight leaf": "tomato_early_blight",
        "Tomato leaf late blight": "tomato_late_blight",
        "Tomato mold leaf": "tomato_leaf_mold",
        "Tomato leaf mosaic virus": "tomato_mosaic_virus",
        "Tomato leaf yellow virus": "tomato_yellow_leaf_curl_virus",
        "Potato leaf early blight": "potato_early_blight",
        "Potato leaf late blight": "potato_late_blight",
        "Corn Gray leaf spot": "corn_gray_leaf_spot",
        "Corn leaf blight": "corn_northern_leaf_blight",
        "Corn rust leaf": "corn_common_rust",
        "Bell_pepper leaf spot": "pepper_bacterial_spot",
        "Apple Scab Leaf": "apple_scab",
        "grape leaf black rot": "grape_black_rot",
        "Squash Powdery mildew leaf": "squash_powdery_mildew",
    }
    annotated = {}
    labels_csv = root / args.plantdoc / "train_labels.csv"
    if labels_csv.exists():
        with labels_csv.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                label = aliases.get(row.get("class", "").strip())
                path = train_dir / row.get("filename", "").strip()
                if not label or not path.exists():
                    continue
                try:
                    box = tuple(int(float(row[k])) for k in ("xmin", "ymin", "xmax", "ymax"))
                except (KeyError, ValueError):
                    box = None
                annotated.setdefault(label, []).append((path, box))

    merged = {}
    for label in {x["true_label"] for x in patterns}:
        folder = merged_dir / label
        merged[label] = [x for x in folder.rglob("*") if x.is_file() and x.suffix.lower() in EXTS]

    output = root / args.output
    manifest = []
    for pattern_index, pattern in enumerate(patterns):
        label = pattern["true_label"]
        sources = annotated.get(label, [])
        lesion_sources = bool(sources)
        if not sources:
            sources = [(x, None) for x in merged.get(label, [])]
        if not sources:
            print(f"[weak-augment] skipped {label}: no training sources")
            continue
        target = output / label
        target.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_pattern):
            source, box = rng.choice(sources)
            with Image.open(source).convert("RGB") as image:
                if box:
                    l, t, r, b = box
                    image = image.crop((max(0, l), max(0, t), min(image.width, r), min(image.height, b)))
                generated = augment(image, rng, lesion=box is not None)
            predicted = pattern.get("predicted", "unknown")
            dest = target / f"weak_{pattern_index:03d}_{i:03d}_vs_{predicted}_{source.stem}.jpg"
            generated.save(dest, quality=95)
            manifest.append({
                "output": str(dest.relative_to(root)),
                "label": label,
                "confused_with": predicted,
                "cause": pattern.get("cause"),
                "priority": pattern.get("priority"),
                "source": str(source.relative_to(root)),
                "source_split": "plantdoc_train_bbox" if box else "merged_training",
                "bbox_crop": box is not None,
            })

    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps({"items": manifest}, indent=2), encoding="utf-8")
    print(f"[weak-augment] patterns={len(patterns)} generated={len(manifest)} output={output}")


if __name__ == "__main__":
    main()
