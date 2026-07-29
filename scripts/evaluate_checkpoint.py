"""Evaluate a checkpoint and compare it with the project baseline.

Usage:
  python scripts/evaluate_checkpoint.py model/checkpoints/pair_lesion_finetuned.pth
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def run(command: list[str], root: Path) -> None:
    print("[evaluate_checkpoint]", " ".join(command))
    subprocess.run(command, cwd=root, check=True)


def preserve(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Checkpoint to evaluate")
    parser.add_argument("--baseline", default="model/checkpoints/best_model.pth")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--plantdoc", default="data/raw/PlantDoc")
    parser.add_argument("--candidate-dir", default="edm/test_suite/plantdoc_review_candidate")
    parser.add_argument("--baseline-dir", default="edm/test_suite/plantdoc_review_baseline")
    parser.add_argument("--comparison", default="model/field_run_comparison.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    candidate = (root / args.checkpoint).resolve()
    baseline = (root / args.baseline).resolve()
    if not candidate.exists():
        raise SystemExit(f"Checkpoint not found: {candidate}")
    if not baseline.exists():
        raise SystemExit(f"Baseline checkpoint not found: {baseline}")

    run([sys.executable, "model/evaluate.py", "--config", args.config,
         "--checkpoint", str(candidate)], root)
    review = root / "edm/test_suite/plantdoc_review"
    run([sys.executable, "edm/test_suite/runner.py", "--config", args.config,
         "--plantdoc", args.plantdoc, "--checkpoint", str(candidate)], root)
    preserve(review, root / args.candidate_dir)
    profile = root / "edm/test_suite/weakness_profile.json"
    if profile.exists():
        shutil.copy2(profile, root / args.candidate_dir / "weakness_profile.json")

    run([sys.executable, "edm/test_suite/runner.py", "--config", args.config,
         "--plantdoc", args.plantdoc, "--checkpoint", str(baseline)], root)
    preserve(review, root / args.baseline_dir)
    if profile.exists():
        shutil.copy2(profile, root / args.baseline_dir / "weakness_profile.json")

    run([sys.executable, "scripts/compare_field_runs.py",
         "--baseline", str(root / args.baseline_dir / "plantdoc_predictions.csv"),
         "--candidate", str(root / args.candidate_dir / "plantdoc_predictions.csv"),
         "--output", args.comparison], root)
    print(f"[evaluate_checkpoint] comparison: {root / args.comparison}")


if __name__ == "__main__":
    main()
