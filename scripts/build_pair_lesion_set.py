"""Build pair-targeted, lesion-focused training data without PlantDoc TEST leakage.

Sources are the merged training corpus and PlantDoc TRAIN bounding boxes only.
The weakness profile supplies true/predicted confusion pairs; predictions are
never used as labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageEnhance

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PAIRS = [
    ("tomato_bacterial_spot", "tomato_septoria_leaf_spot"),
    ("potato_early_blight", "potato_late_blight"),
    ("corn_gray_leaf_spot", "corn_northern_leaf_blight"),
]


def aug(image, rng):
    w, h = image.size
    scale = rng.uniform(0.85, 1.0)
    cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
    x, y = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
    image = image.crop((x, y, x + cw, y + ch)).resize((224, 224), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(.85, 1.15))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(.85, 1.15))
    return image.rotate(rng.uniform(-10, 10), Image.Resampling.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="edm/test_suite/plantdoc_review_candidate/weakness_profile.json")
    ap.add_argument("--training-dir", default="data/merged")
    ap.add_argument("--plantdoc", default="data/raw/PlantDoc")
    ap.add_argument("--output-dir", default="data/augmented_pair_lesions")
    ap.add_argument("--per-pair", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root = Path.cwd().resolve(); rng = random.Random(a.seed)
    training = (root / a.training_dir).resolve()
    test_dir = (root / a.plantdoc / "TEST").resolve()
    train_dir = (root / a.plantdoc / "TRAIN").resolve()
    if test_dir == training or test_dir in training.parents:
        raise SystemExit("Refusing to use PlantDoc TEST")
    profile = json.loads((root / a.profile).read_text(encoding="utf-8"))
    profile_pairs = {(p.get("true_label"), p.get("predicted")): p for p in profile.get("patterns", [])}

    # Collect annotated PlantDoc TRAIN crops by canonical label.
    train_csv = root / a.plantdoc / "train_labels.csv"
    crops = {label: [] for pair in PAIRS for label in pair}
    if train_csv.exists():
        with train_csv.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                label = row.get("class", "").strip()
                canonical = {"Tomato leaf bacterial spot": "tomato_bacterial_spot",
                             "Tomato Septoria leaf spot": "tomato_septoria_leaf_spot",
                             "Potato leaf early blight": "potato_early_blight",
                             "Potato leaf late blight": "potato_late_blight",
                             "Corn Gray leaf spot": "corn_gray_leaf_spot",
                             "Corn leaf blight": "corn_northern_leaf_blight"}.get(label)
                path = train_dir / row.get("filename", "").strip()
                if canonical in crops and path.exists():
                    try:
                        box = tuple(int(float(row[k])) for k in ("xmin", "ymin", "xmax", "ymax"))
                        crops[canonical].append((path, box))
                    except (KeyError, ValueError):
                        pass

    manifest = []
    for true_label, confused_label in PAIRS:
        sources = crops[true_label]
        if not sources:
            sources = [(p, None) for p in (training / true_label).rglob("*") if p.suffix.lower() in EXTS]
        if not sources:
            print(f"[pair] no sources for {true_label}")
            continue
        out = root / a.output_dir / true_label
        out.mkdir(parents=True, exist_ok=True)
        for i in range(a.per_pair):
            source, box = rng.choice(sources)
            with Image.open(source).convert("RGB") as image:
                if box:
                    l, t, r, b = box
                    image = image.crop((max(0, l), max(0, t), min(image.width, r), min(image.height, b)))
                generated = aug(image, rng)
            dest = out / f"pair_{i:04d}_vs_{confused_label}_{source.stem}.jpg"
            generated.save(dest, quality=95)
            manifest.append({"output": str(dest.relative_to(root)), "label": true_label,
                             "confused_with": confused_label, "source": str(source.relative_to(root)),
                             "bbox_crop": bool(box), "profile_pattern": profile_pairs.get((true_label, confused_label))})
    (root / a.output_dir).mkdir(parents=True, exist_ok=True)
    (root / a.output_dir / "manifest.json").write_text(json.dumps({"items": manifest}, indent=2), encoding="utf-8")
    print(f"[pair] generated={len(manifest)} output={root / a.output_dir}")


if __name__ == "__main__":
    main()
