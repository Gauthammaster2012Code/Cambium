"""
data/pipeline.py
~~~~~~~~~~~~~~~~
Dataset pipeline for the AI Plant Disease Detector.

Responsibilities:
  - build_class_map()         : scans source dirs, writes data/class_map.json
  - build_plantdoc_class_map(): reads PlantDoc test_labels.csv class column, writes
                                data/plantdoc_class_map.json
  - merge_datasets()          : normalises labels and copies images into a unified
                                ImageFolder-compatible tree
  - verify_plantdoc_separation(): asserts no PlantDoc filenames appear in the merged
                                  training tree

CLI usage:
    python data/pipeline.py --source-dirs data/raw/train data/raw/valid \\
                             --output-dir data/merged \\
                             --plantdoc-dir data/raw/PlantDoc \\
                             --config config/config.yaml
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

import yaml
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.runtime import resolve_config_paths

CANONICAL_ALIASES = {
    "apple_scab_leaf": "apple_scab",
    "grape_leaf_black_rot": "grape_black_rot",
    "tomato_mold_leaf": "tomato_leaf_mold",
    "tomato_leaf_yellow_virus": "tomato_yellow_leaf_curl_virus",
    "tomato_leaf_mosaic_virus": "tomato_mosaic_virus",
    "tomato_tomato_yellowleaf_curl_virus": "tomato_yellow_leaf_curl_virus",
    "tomato_tomato_mosaic_virus": "tomato_mosaic_virus",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _load_existing_class_map(path: str) -> dict:
    """Load the hand-curated class_map.json if it exists."""
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
        # Strip the _comment key
        return {
            k: _canonical_id(v) if isinstance(v, str) else v
            for k, v in data.items() if not k.startswith("_")
        }
    return {}


# ---------------------------------------------------------------------------
# build_class_map
# ---------------------------------------------------------------------------

def build_class_map(source_dirs: list[str], output_path: str = "data/class_map.json") -> dict:
    """
    Scans *source_dirs* for subdirectory names (which ImageFolder uses as class labels),
    maps them through the hand-curated class_map.json, and writes the result back.

    Any directory name NOT already in the hand-curated map is added as
    ``unknown_{dirname}`` so the pipeline never silently drops a class.

    Returns the final mapping dict.
    """
    existing = _load_existing_class_map(output_path)

    discovered: set[str] = set()
    for src in source_dirs:
        src_path = Path(src)
        if not src_path.exists():
            print(f"[pipeline] Warning: source dir does not exist: {src}")
            continue
        for entry in src_path.iterdir():
            if entry.is_dir():
                discovered.add(entry.name)

    new_entries: dict[str, str] = {}
    for raw_label in sorted(discovered):
        if raw_label not in existing:
            disease_id = _canonical_id(raw_label)
            new_entries[raw_label] = disease_id
            print(f"[pipeline] New class discovered (not in map): {raw_label!r} → {disease_id!r}")

    merged = {**existing, **new_entries}

    # Write back (preserving _comment)
    output = {"_comment": "Auto-updated by data/pipeline.py. Hand-curate entries as needed."}
    output.update(merged)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"[pipeline] class_map.json: {len(merged)} entries → {output_path}")
    return merged


def _canonical_id(label: str) -> str:
    """Convert a dataset label into a stable, usable class id."""
    value = label.strip().lower()
    for token in ("___", "__", "_(", "(", ")", ","):
        value = value.replace(token, "_")
    value = value.replace(" ", "_").replace("-", "_")
    while "__" in value:
        value = value.replace("__", "_")
    value = value.strip("_/")
    return CANONICAL_ALIASES.get(value, value)


# ---------------------------------------------------------------------------
# build_plantdoc_class_map
# ---------------------------------------------------------------------------

def build_plantdoc_class_map(
    plantdoc_dir: str,
    existing_class_map_path: str = "data/class_map.json",
    output_path: str = "data/plantdoc_class_map.json",
) -> dict:
    """
    Reads PlantDoc's ``test_labels.csv`` (TF Object Detection CSV format:
    filename, class, xmin, ymin, xmax, ymax) and enumerates all unique class
    strings in the ``class`` column.

    Maps each through the hand-curated ``plantdoc_class_map.json`` if it exists,
    otherwise attempts a lookup in the training class_map.  Unknown classes are
    flagged as ``unmapped_{...}`` so they surface immediately.

    Writes ``data/plantdoc_class_map.json`` and returns the mapping dict.
    """
    csv_path = Path(plantdoc_dir) / "test_labels.csv"
    if not csv_path.exists():
        print(f"[pipeline] Warning: {csv_path} not found. PlantDoc map not updated.")
        return _load_existing_class_map(output_path)

    existing_pd_map = _load_existing_class_map(output_path)
    train_map = _load_existing_class_map(existing_class_map_path)

    pd_classes: set[str] = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls = row.get("class", "").strip()
            if cls:
                pd_classes.add(cls)

    mapping: dict[str, str] = {}
    for cls in sorted(pd_classes):
        if cls in existing_pd_map:
            mapping[cls] = existing_pd_map[cls]
        elif cls in train_map:
            mapping[cls] = train_map[cls]
        else:
            disease_id = f"unmapped_{cls.lower().replace(' ', '_')}"
            mapping[cls] = disease_id
            print(f"[pipeline] PlantDoc class not in any map: {cls!r} → {disease_id!r}")

    output = {
        "_comment": (
            "Maps PlantDoc test_labels.csv class strings to canonical disease_id. "
            "Auto-updated by data/pipeline.py. Verify against actual CSV."
        )
    }
    output.update(mapping)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"[pipeline] plantdoc_class_map.json: {len(mapping)} entries → {output_path}")
    return mapping


# ---------------------------------------------------------------------------
# merge_datasets
# ---------------------------------------------------------------------------

def merge_datasets(
    source_dirs: list[str],
    output_dir: str,
    class_map: dict,
    copy: bool = True,
) -> dict[str, int]:
    """
    Merges multiple source datasets (each an ImageFolder-style tree) into
    *output_dir*, normalising directory names through *class_map*.

    If *copy* is True, images are copied (safe); if False, symlinks are used
    (faster, Linux/macOS only).

    Returns a dict of {disease_id: image_count} for the merged corpus.
    """
    out_path = Path(output_dir)
    counts: dict[str, int] = {}

    for src in source_dirs:
        src_path = Path(src)
        if not src_path.exists():
            print(f"[pipeline] Skipping missing source dir: {src}")
            continue

        for class_dir in src_path.iterdir():
            if not class_dir.is_dir():
                continue
            raw_label = class_dir.name
            disease_id = _canonical_id(class_map.get(raw_label, raw_label))
            image_files = [
                img_file for img_file in class_dir.iterdir()
                if img_file.is_file() and img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            ]
            if not image_files:
                print(f"[pipeline]   skipping empty class {raw_label!r}")
                continue

            dest_dir = out_path / disease_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            n = 0
            for img_file in image_files:
                    dest_file = dest_dir / img_file.name
                    if not dest_file.exists():
                        if copy:
                            shutil.copy2(img_file, dest_file)
                        else:
                            os.symlink(img_file.resolve(), dest_file)
                    n += 1

            counts[disease_id] = counts.get(disease_id, 0) + n
            print(f"[pipeline]   {raw_label!r} → {disease_id!r}: {n} images")

    total = sum(counts.values())
    print(f"[pipeline] Merge complete: {total} images across {len(counts)} classes → {output_dir}")
    return counts


# ---------------------------------------------------------------------------
# verify_plantdoc_separation
# ---------------------------------------------------------------------------

def verify_plantdoc_separation(plantdoc_dir: str, train_dir: str) -> bool:
    """
    Asserts that no filename present in PlantDoc TEST/ appears in the merged
    training tree. Returns True if clean, raises AssertionError if contaminated.
    """
    pd_test = Path(plantdoc_dir) / "TEST"
    if not pd_test.exists():
        print(f"[pipeline] PlantDoc TEST/ not found at {pd_test}; skipping separation check.")
        return True

    def file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    pd_files = [f for f in pd_test.rglob("*") if f.is_file()]
    train_path = Path(train_dir)
    if not train_path.exists():
        print(f"[pipeline] Training dir {train_dir} not found; skipping separation check.")
        return True

    def hashes(paths):
        result = set()
        for path in paths:
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}: continue
            result.add(file_hash(path))
        return result
    test_hashes = hashes(pd_files)
    duplicate_hashes = []
    for train_file in train_path.rglob("*"):
        if not train_file.is_file() or train_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        train_hash = file_hash(train_file)
        if train_hash in test_hashes:
            duplicate_hashes.append(train_file)
    if duplicate_hashes:
        raise AssertionError(
            f"[pipeline] DATA LEAKAGE DETECTED: {len(duplicate_hashes)} identical "
            f"PlantDoc test images found in training dir. First 5: "
            f"{[str(p) for p in duplicate_hashes[:5]]}"
        )

    print(f"[pipeline] Separation check passed: no identical PlantDoc test images in training set.")
    return True


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="AI Plant Disease Detector — Data Pipeline")
    p.add_argument("--source-dirs", nargs="+", required=True,
                   help="Source dataset directories (ImageFolder-style)")
    p.add_argument("--output-dir", default="data/merged",
                   help="Output directory for merged dataset")
    p.add_argument("--plantdoc-dir", default="data/raw/PlantDoc",
                   help="PlantDoc Object Detection Dataset root")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--no-copy", action="store_true",
                   help="Use symlinks instead of copying (Linux/macOS only)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    project_root = Path(args.config).resolve().parent.parent
    args.source_dirs = [str(Path(p) if Path(p).is_absolute() else project_root / p) for p in args.source_dirs]
    args.output_dir = str(Path(args.output_dir) if Path(args.output_dir).is_absolute() else project_root / args.output_dir)
    args.plantdoc_dir = str(Path(args.plantdoc_dir) if Path(args.plantdoc_dir).is_absolute() else project_root / args.plantdoc_dir)
    class_map_path = str(project_root / "data" / "class_map.json")
    plantdoc_map_path = str(project_root / "data" / "plantdoc_class_map.json")

    # --- Step 1: update class_map from discovered source dirs ---
    class_map = build_class_map(
        source_dirs=args.source_dirs,
        output_path=class_map_path,
    )

    # --- Step 2: build PlantDoc class map from CSV ---
    build_plantdoc_class_map(
        plantdoc_dir=args.plantdoc_dir,
        existing_class_map_path=class_map_path,
        output_path=plantdoc_map_path,
    )

    # --- Step 3: merge datasets ---
    merge_datasets(
        source_dirs=args.source_dirs,
        output_dir=args.output_dir,
        class_map=class_map,
        copy=not args.no_copy,
    )

    # --- Step 4: verify PlantDoc not in training set ---
    verify_plantdoc_separation(
        plantdoc_dir=args.plantdoc_dir,
        train_dir=args.output_dir,
    )

    print("[pipeline] All steps complete.")
