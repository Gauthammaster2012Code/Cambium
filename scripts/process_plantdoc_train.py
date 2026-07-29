"""Prepare PlantDoc TRAIN for classification training.

PlantDoc TRAIN is a flat Pascal-VOC directory (JPEG/XML pairs), while the
project's classifier expects ImageFolder directories.  This script:

1. reads the XML disease labels and copies images into class folders;
2. augments those field-training images with the existing augmentation script;
3. runs data/pipeline.py with the lab sources plus both field directories.

PlantDoc TEST is never read as a training source and is never augmented.

Example:
    python scripts/process_plantdoc_train.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALIASES = {
    "apple_scab_leaf": "apple_scab",
    "grape_leaf_black_rot": "grape_black_rot",
    "tomato_mold_leaf": "tomato_leaf_mold",
    "tomato_leaf_yellow_virus": "tomato_yellow_leaf_curl_virus",
    "tomato_leaf_mosaic_virus": "tomato_mosaic_virus",
}
NON_DISEASE_IDS = {"potato_leaf"}


def canonical_id(label: str) -> str:
    value = label.strip().lower()
    for ch in " /\\-():,.'\"":
        value = value.replace(ch, "_")
    while "__" in value:
        value = value.replace("__", "_")
    value = value.strip("_")
    return ALIASES.get(value, value)


def load_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    import json
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def prepare_imagefolder(source: Path, output: Path, class_map: dict[str, str], force: bool, excluded_hashes: set[str]) -> tuple[int, int, int]:
    if not source.exists():
        raise FileNotFoundError(f"PlantDoc TRAIN not found: {source}")
    if output.exists():
        if not force:
            raise FileExistsError(f"Output exists: {output}. Re-run with --force to replace it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    copied = skipped = multi = 0
    excluded_unmapped = 0
    for xml_path in sorted(source.glob("*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
            filename = root.findtext("filename") or (xml_path.stem + ".jpg")
            image_path = source / filename
            if not image_path.exists():
                candidates = [p for p in source.iterdir() if p.stem == xml_path.stem and p.suffix.lower() in IMAGE_EXTENSIONS]
                image_path = candidates[0] if candidates else image_path
            if not image_path.exists():
                skipped += 1
                continue
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in excluded_hashes:
                skipped += 1
                continue

            labels = [n.text.strip() for n in root.findall("./object/name") if n.text and n.text.strip()]
            if not labels:
                skipped += 1
                continue
            if len(set(labels)) > 1:
                multi += 1
            raw_label = Counter(labels).most_common(1)[0][0]
            disease_id = class_map.get(raw_label, canonical_id(raw_label))
            # Generic labels such as "Tomato leaf" or "Apple leaf" do not
            # identify a disease and cannot safely be treated as healthy.
            if str(disease_id).startswith("unmapped_") or str(disease_id) in NON_DISEASE_IDS:
                excluded_unmapped += 1
                continue
            target = output / disease_id
            target.mkdir(parents=True, exist_ok=True)
            # Prefix with the XML stem to avoid collisions across source names.
            shutil.copy2(image_path, target / f"{xml_path.stem}{image_path.suffix.lower()}")
            copied += 1
        except (ET.ParseError, OSError) as exc:
            print(f"[warn] skipped {xml_path.name}: {exc}", file=sys.stderr)
            skipped += 1
    return copied, skipped, multi, excluded_unmapped


def run(command: list[str], cwd: Path) -> None:
    print("[run]", " ".join(f'"{x}"' if " " in x else x for x in command))
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantdoc-train", default=str(root / "data/raw/PlantDoc/TRAIN"))
    parser.add_argument("--processed-dir", default=str(root / "data/processed/PlantDoc_train"))
    parser.add_argument("--augmented-dir", default=str(root / "data/processed/PlantDoc_train_augmented"))
    parser.add_argument("--merged-dir", default=str(root / "data/merged"))
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--force", action="store_true", help="Replace generated processed/augmented directories.")
    args = parser.parse_args()

    train = Path(args.plantdoc_train)
    processed = Path(args.processed_dir)
    augmented = Path(args.augmented_dir)
    merged = Path(args.merged_dir)
    class_map = load_map(root / "data/class_map.json")
    class_map.update(load_map(root / "data/plantdoc_class_map.json"))
    test_dir = root / "data/raw/PlantDoc/TEST"
    excluded_hashes = {
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in test_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }

    copied, skipped, multi, excluded = prepare_imagefolder(train, processed, class_map, args.force, excluded_hashes)
    print(f"[plantdoc] copied={copied}, skipped={skipped}, multi-label images={multi}, excluded generic/unmapped={excluded}")
    if copied == 0:
        raise RuntimeError("No PlantDoc TRAIN images were prepared.")

    if augmented.exists():
        if not args.force:
            raise FileExistsError(f"Output exists: {augmented}. Re-run with --force to replace it.")
        shutil.rmtree(augmented)

    if merged.exists():
        if not args.force:
            raise FileExistsError(
                f"Merged output exists: {merged}. Re-run with --force to rebuild it cleanly."
            )
        shutil.rmtree(merged)

    run([sys.executable, str(root / "scripts/augment_merged_dataset.py"),
         "--data-dir", str(processed), "--output-dir", str(augmented),
         "--multiplier", str(args.multiplier), "--img-size", str(args.img_size),
         "--allow-field-train"], root)

    sources = [
        root / "data/raw/NewPlantDiseasesDataset/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train",
        root / "data/raw/NewPlantDiseasesDataset/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/valid",
        root / "data/raw/MultiplePlantDiseases/dataset",
        root / "data/raw/PlantVillage/PlantVillage",
        processed,
        augmented,
    ]
    missing = [str(p) for p in sources if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing merge source(s):\n  " + "\n  ".join(missing))

    run([sys.executable, str(root / "data/pipeline.py"), "--source-dirs", *map(str, sources),
         "--output-dir", str(merged), "--plantdoc-dir", str(root / "data/raw/PlantDoc")], root)
    print("[plantdoc] Complete. PlantDoc TEST was not used or modified.")


if __name__ == "__main__":
    main()
