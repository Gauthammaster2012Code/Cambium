"""
scripts/decode_plantwild_parquet.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
PlantWild (and many other HuggingFace image datasets) ships as Parquet
shards -- each row holds an embedded image (as raw bytes) plus a label --
rather than a folder of loose .jpg files. data/pipeline.py's merge step
expects an ImageFolder-style tree (one subfolder per class, full of image
files), so this script decodes the Parquet shards into exactly that shape
before PlantWild can be merged into data/merged.

SCHEMA HANDLING: HF Parquet image columns are not perfectly standardized
across datasets. This script is defensive about it:
  1. It first PRINTS the schema and one sample row so you can sanity-check
     it against what actually got downloaded, before writing anything
     (unless --yes is passed).
  2. It looks for an image column named one of: image, img, picture, photo.
     HF's Image feature usually stores it as a dict {'bytes': ..., 'path': ...}
     or, less commonly, as raw bytes directly -- both are handled.
  3. It looks for a label column named one of: label, class, disease,
     category. If the column is already a string (e.g. "Tomato Early
     Blight"), that string is slugified into a class folder name. If it's
     an integer (a ClassLabel index), it checks the Parquet file's embedded
     schema metadata for the int->name mapping; if that's not present, it
     falls back to writing class folders named class_<int> and prints a
     loud warning so you know to relabel them manually.

CLI usage:
    # Inspect first -- no files written
    python scripts/decode_plantwild_parquet.py --inspect-only

    # Full decode
    python scripts/decode_plantwild_parquet.py

    # Decode a different Parquet-based dataset dropped in the same shape
    python scripts/decode_plantwild_parquet.py --input-dir data/raw/PlantWild --output-dir data/raw/PlantWild_decoded
"""

import argparse
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

IMAGE_COL_CANDIDATES = ["image", "img", "picture", "photo"]
LABEL_COL_CANDIDATES = ["label", "class", "disease", "category", "disease_name"]


def slugify(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def find_column(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def extract_image_bytes(value):
    """Handle the two common HF Image-feature encodings."""
    if isinstance(value, dict):
        if "bytes" in value and value["bytes"] is not None:
            return value["bytes"]
        if "path" in value and value["path"]:
            # Path-only rows point at a separate file next to the parquet --
            # rare for fully-embedded datasets, but handle it just in case.
            p = Path(value["path"])
            if p.exists():
                return p.read_bytes()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return None


def main():
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", default=str(project_root / "data" / "raw" / "PlantWild"),
                         help="Folder containing the downloaded .parquet shards")
    parser.add_argument("--output-dir", default=str(project_root / "data" / "raw" / "PlantWild_decoded"),
                         help="Where decoded class folders of images are written")
    parser.add_argument("--inspect-only", action="store_true",
                         help="Print schema + a sample row from the first shard, then exit -- writes nothing")
    parser.add_argument("--yes", action="store_true",
                         help="Skip the schema confirmation prompt and decode immediately")
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError:
        print("Installing pandas + pyarrow (needed to read Parquet) ...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "pandas", "pyarrow"], check=True)
        import pandas as pd

    from PIL import Image

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    shards = sorted(input_dir.rglob("*.parquet"))
    if not shards:
        print(f"No .parquet files found under {input_dir}.")
        print("If the download actually produced .jpg/.png files directly, you don't need this "
              "script -- data/raw/PlantWild is already in the right shape for data/pipeline.py.")
        sys.exit(1)

    print(f"Found {len(shards)} Parquet shard(s) under {input_dir}:")
    for s in shards:
        print(f"  - {s.relative_to(input_dir)}  ({s.stat().st_size / 1e6:.1f} MB)")

    # --- Inspect the first shard ---
    first_df = pd.read_parquet(shards[0])
    print(f"\nColumns in {shards[0].name}: {list(first_df.columns)}")
    print(f"Row count in this shard: {len(first_df)}")

    image_col = find_column(first_df.columns, IMAGE_COL_CANDIDATES)
    label_col = find_column(first_df.columns, LABEL_COL_CANDIDATES)

    print(f"\nDetected image column: {image_col!r}")
    print(f"Detected label column: {label_col!r}")

    if image_col is None:
        print("\nERROR: could not find an image column automatically. "
              "Open the printed column list above and tell me which column holds the image "
              "data -- I'll adjust the script.")
        sys.exit(1)

    sample_row = first_df.iloc[0]
    sample_label = sample_row[label_col] if label_col else "(no label column found)"
    print(f"\nSample row[0] label value: {sample_label!r} (type: {type(sample_label).__name__})")

    label_map = None
    if label_col and pd.api.types.is_integer_dtype(first_df[label_col]):
        # Try to recover int -> name mapping from the Parquet file's embedded
        # Arrow schema metadata (HF stores ClassLabel names there).
        try:
            import pyarrow.parquet as pq
            schema = pq.read_schema(shards[0])
            field = schema.field(label_col)
            meta = field.metadata or {}
            hf_meta_key = b"huggingface" if b"huggingface" in meta else None
            if hf_meta_key:
                hf_meta = json.loads(meta[hf_meta_key])
                names = (
                    hf_meta.get("info", {})
                    .get("features", {})
                    .get(label_col, {})
                    .get("names")
                )
                if names:
                    label_map = {i: n for i, n in enumerate(names)}
        except Exception as e:
            print(f"  (could not recover label names from schema metadata: {e})")

        if label_map:
            print(f"  Recovered {len(label_map)} class names from embedded schema metadata.")
        else:
            print("  WARNING: label column is an integer with no recoverable name mapping. "
                  "Class folders will be named class_<int> -- you'll need to relabel these "
                  "by hand before merging (compare against the PlantWild paper's class list).")

    if args.inspect_only:
        print("\n--inspect-only set -- stopping here, nothing written.")
        return

    if not args.yes:
        resp = input("\nProceed with decoding using the detected columns above? [y/N] ").strip().lower()
        if resp != "y":
            print("Aborted. Re-run with --yes once you've confirmed the schema, "
                  "or with corrected --input-dir if this pointed at the wrong folder.")
            return

    output_dir.mkdir(parents=True, exist_ok=True)
    class_counts = Counter()
    total_written = 0
    total_failed = 0

    for shard_path in shards:
        print(f"\nDecoding {shard_path.name} ...")
        df = pd.read_parquet(shard_path)
        img_col = image_col
        lbl_col = label_col

        for idx, row in df.iterrows():
            raw_bytes = extract_image_bytes(row[img_col])
            if raw_bytes is None:
                total_failed += 1
                continue

            if lbl_col is not None:
                raw_label = row[lbl_col]
                if label_map is not None and isinstance(raw_label, (int,)):
                    class_name = slugify(label_map.get(int(raw_label), f"class_{raw_label}"))
                elif isinstance(raw_label, str):
                    class_name = slugify(raw_label)
                else:
                    class_name = f"class_{raw_label}"
            else:
                class_name = "unlabeled"

            class_dir = output_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            try:
                img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                out_path = class_dir / f"{shard_path.stem}_{idx}.jpg"
                img.save(out_path, quality=92)
                class_counts[class_name] += 1
                total_written += 1
            except Exception as e:
                print(f"  [warn] failed to decode row {idx}: {e}", file=sys.stderr)
                total_failed += 1

    print("\n==================== SUMMARY ====================")
    print(f"Images written: {total_written}")
    print(f"Failed rows:    {total_failed}")
    print(f"Classes found:  {len(class_counts)}")
    print(f"Output dir:     {output_dir}")
    print("===================================================")
    print("\nNext step: review the class folder names under the output dir above, add any "
          "needed entries to data/class_map.json, then feed this folder into data/pipeline.py's "
          "merge step alongside your other source dirs.")

    counts_path = output_dir / "_class_counts.json"
    with open(counts_path, "w") as f:
        json.dump(dict(sorted(class_counts.items())), f, indent=2)
    print(f"Per-class counts written to {counts_path}")


if __name__ == "__main__":
    main()
