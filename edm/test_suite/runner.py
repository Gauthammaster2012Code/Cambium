"""
edm/test_suite/runner.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Orchestrates the full offline EDM test suite (KDM-analog) on PlantDoc.

Pipeline per image:
  1. Read test_labels.csv (TF OD CSV: filename, class, xmin, ymin, xmax, ymax)
  2. Predict → raw logits → top-K classes + confidence (softmax at display time)
  3. Grad-CAM++ → heatmap
  4. AttentionAuditor → {iou, pointing_game_hit}
  5. MistakeDetector → {is_mistake, cause, ...}  [Bug 2+3 fix applied]
  6. PatternClusterer → patterns
  7. WeaknessProfiler → ranked patterns → weakness_profile.json

PlantDoc multi-row handling:
  Images with multiple annotated rows in test_labels.csv (multiple lesions)
  use the highest-confidence predicted class for ground-truth matching,
  consistent with the single-dominant-disease-per-image scope.

CLI usage:
    python edm/test_suite/runner.py --config config/config.yaml \\
                                     --plantdoc data/raw/PlantDoc \\
                                     --checkpoint model/checkpoints/best_model.pth
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from model.architecture import build_model, load_checkpoint, get_confidence
from edm.gradcam import GradCAMPlusPlus
from edm.test_suite.attention_auditor import AttentionAuditor
from edm.test_suite.mistake_detector import MistakeDetector
from edm.test_suite.pattern_clusterer import PatternClusterer
from edm.test_suite.weakness_profiler import WeaknessProfiler
from config.runtime import resolve_config_paths


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_test_labels(csv_path: str) -> dict[str, list[dict]]:
    """
    Read test_labels.csv and return a dict keyed by filename.

    CSV schema (TF Object Detection format):
        filename, class, xmin, ymin, xmax, ymax

    Returns:
        {filename: [{"class": str, "bbox": [xmin, ymin, xmax, ymax]}, ...]}
    """
    annotations: dict[str, list[dict]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row["filename"].strip()
            cls = row["class"].strip()
            try:
                bbox = [
                    float(row["xmin"]), float(row["ymin"]),
                    float(row["xmax"]), float(row["ymax"]),
                ]
            except (KeyError, ValueError):
                bbox = [0, 0, 0, 0]
            annotations[fname].append({"class": cls, "bbox": bbox})
    return dict(annotations)


def load_class_maps(config: dict) -> tuple[dict, dict]:
    """Load class_map.json (training) and plantdoc_class_map.json."""
    with open(config["paths"]["class_map"]) as f:
        train_map_raw = json.load(f)
    train_map = {k: v for k, v in train_map_raw.items() if not k.startswith("_")}

    with open(config["paths"]["plantdoc_map"]) as f:
        pd_map_raw = json.load(f)
    pd_map = {k: v for k, v in pd_map_raw.items() if not k.startswith("_")}

    return train_map, pd_map


def load_training_counts(merged_dir: str, train_map: dict) -> dict[str, int]:
    """
    Count training images per disease_id from the merged dataset directory.
    Returns {disease_id: count}.
    """
    counts: dict[str, int] = {}
    p = Path(merged_dir)
    if not p.exists():
        return counts
    for class_dir in p.iterdir():
        if class_dir.is_dir():
            disease_id = class_dir.name  # Already in disease_id form post-merge
            n = sum(1 for f in class_dir.iterdir()
                    if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
            counts[disease_id] = counts.get(disease_id, 0) + n
    return counts


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def get_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.15)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(config: dict, plantdoc_dir: str, checkpoint_path: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[runner] Device: {device}")

    # --- Load class maps ---
    train_map, pd_map = load_class_maps(config)
    training_counts = load_training_counts(config["paths"]["data_merged"], train_map)
    print(f"[runner] Training counts loaded for {len(training_counts)} disease classes.")

    # --- Load PlantDoc test annotations ---
    csv_path = Path(plantdoc_dir) / "test_labels.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"test_labels.csv not found at {csv_path}. "
            f"Download PlantDoc from: https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset"
        )
    annotations = load_test_labels(str(csv_path))
    test_image_dir = Path(plantdoc_dir) / "TEST"
    print(f"[runner] {len(annotations)} annotated PlantDoc images found.")

    # --- Model ---
    # Infer num_classes from merged dataset
    merged_path = Path(config["paths"]["data_merged"])
    if merged_path.exists():
        num_classes = len([d for d in merged_path.iterdir() if d.is_dir()])
    else:
        num_classes = 38  # PlantVillage default
    print(f"[runner] num_classes={num_classes}")

    model = build_model(num_classes=num_classes, pretrained=False).to(device)
    load_checkpoint(model, checkpoint_path, device=str(device))
    model.eval()

    # --- EDM components ---
    gradcam_cfg = config.get("gradcam", {})
    attention_cfg = config.get("attention_auditor", {})
    mistake_cfg = config.get("mistake_detector", {})
    weakness_cfg = config.get("weakness_profiler", {})

    gradcam = GradCAMPlusPlus(model, model.get_last_conv_layer())
    auditor = AttentionAuditor(gradcam_threshold=gradcam_cfg.get("threshold", 0.20))
    detector = MistakeDetector(
        iou_threshold=attention_cfg.get("iou_threshold", 0.30),
        iou_boundary=attention_cfg.get("iou_boundary", 0.05),
        undertrained_threshold=mistake_cfg.get("undertrained_threshold", 50),
    )

    # --- Build idx_to_disease_id map ---
    # Load from checkpoint directory
    idx_map_path = Path(config["paths"]["checkpoint_dir"]) / "idx_to_class.json"
    if idx_map_path.exists():
        with open(idx_map_path) as f:
            idx_to_raw: dict[str, str] = json.load(f)
        # Map raw label → disease_id
        idx_to_disease: dict[int, str] = {
            int(k): train_map.get(v, v) for k, v in idx_to_raw.items()
        }
    else:
        print(f"[runner] Warning: idx_to_class.json not found at {idx_map_path}. "
              f"Run training first.")
        idx_to_disease = {}

    tf = get_transform(config["dataset"]["image_size"])
    top_k = config.get("inference", {}).get("top_k", 3)

    # --- Main loop ---
    mistake_records: list[dict] = []
    n_correct = 0
    n_total = 0
    n_skipped_unmapped = 0
    evaluation_rows: list[dict] = []
    attention_rows: list[dict] = []
    true_labels: list[str] = []
    predicted_labels: list[str] = []
    review_dir = Path(config["paths"]["weakness_profile"]).parent / "plantdoc_review"
    review_dir.mkdir(parents=True, exist_ok=True)
    review_count = 0

    for filename, annots in tqdm(annotations.items(), desc="PlantDoc test set"):
        img_path = test_image_dir / filename
        if not img_path.exists():
            # Try without subdir
            candidates = list(test_image_dir.rglob(filename))
            if not candidates:
                continue
            img_path = candidates[0]

        # Load image
        try:
            pil_img = Image.open(img_path).convert("RGB")
        except Exception:
            continue

        orig_w, orig_h = pil_img.size
        image_tensor = tf(pil_img).unsqueeze(0).to(device)
        image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # Forward pass
        with torch.no_grad():
            logits = model(image_tensor)
        probs = get_confidence(logits).squeeze(0)
        top_k_indices = torch.topk(probs, min(top_k, probs.shape[0])).indices.tolist()
        top_k_classes = [idx_to_disease.get(i, f"class_{i}") for i in top_k_indices]
        top_k_confs = [float(probs[i]) for i in top_k_indices]

        predicted_class = top_k_classes[0] if top_k_classes else "unknown"
        predicted_idx = top_k_indices[0] if top_k_indices else 0
        confidence = top_k_confs[0] if top_k_confs else 0.0

        # Grad-CAM++ — backprop from raw logit for predicted class
        heatmap = gradcam.generate(image_tensor, class_idx=predicted_idx)

        # Ignore generic PlantDoc labels that cannot be compared to a disease
        # classifier (for example, "Tomato leaf" or "Apple leaf").
        mapped_annots = [
            ann for ann in annots
            if not pd_map.get(ann["class"], f"unmapped_{ann['class']}").startswith("unmapped_")
        ]
        if not mapped_annots:
            n_skipped_unmapped += 1
            continue

        # PlantDoc multi-row handling: use highest-confidence prediction's class
        # for ground-truth matching, pick the annotation for that class if present
        # (single-dominant-disease-per-image scope)
        gt_annot = None
        for ann in mapped_annots:
            ann_disease_id = pd_map.get(ann["class"], f"unmapped_{ann['class']}")
            if ann_disease_id == predicted_class:
                gt_annot = ann
                break
        if gt_annot is None:
            gt_annot = mapped_annots[0]  # fall back to first mapped annotation

        true_class_str = gt_annot["class"]
        true_label = pd_map.get(true_class_str, f"unmapped_{true_class_str}")
        gt_bbox = gt_annot["bbox"]

        row = {
            "filename": filename,
            "true_label": true_label,
            "predicted_label": predicted_class,
            "confidence": round(confidence, 6),
            "top_3": json.dumps([
                {"label": label, "confidence": round(conf, 6)}
                for label, conf in zip(top_k_classes, top_k_confs)
            ]),
        }
        evaluation_rows.append(row)
        true_labels.append(true_label)
        predicted_labels.append(predicted_class)
        print(
            f"[plantdoc] {filename} | true={true_label} | "
            f"pred={predicted_class} | confidence={confidence:.4f} | "
            f"top3={list(zip(top_k_classes, [round(c, 4) for c in top_k_confs]))}"
        )

        # Attention Auditor
        audit = auditor.score(heatmap, gt_bbox, (orig_w, orig_h))
        attention_rows.append({
            "filename": filename,
            "true_label": true_label,
            "predicted_label": predicted_class,
            "confidence": round(confidence, 6),
            "iou": audit["iou"],
            "pointing_game_hit": audit["pointing_game_hit"],
            "bbox": json.dumps(gt_bbox),
            "image_width": orig_w,
            "image_height": orig_h,
        })

        # Mistake Detector — Bug 2 + 3 fix: pass both iou AND pointing_game_hit
        result = detector.detect(
            predicted=predicted_class,
            true_label=true_label,
            iou=audit["iou"],
            pointing_game_hit=audit["pointing_game_hit"],
            training_counts=training_counts,
        )
        result["filename"] = filename

        if not result["is_mistake"]:
            n_correct += 1
        mistake_records.append(result)
        n_total += 1

        if result["is_mistake"] and review_count < 30:
            heat_uint8 = np.uint8(np.clip(heatmap, 0, 1) * 255)
            heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
            heat_color = cv2.resize(heat_color, (orig_w, orig_h))
            original = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            overlay = cv2.addWeighted(original, 0.55, heat_color, 0.45, 0)
            review_path = review_dir / f"{review_count + 1:02d}_{Path(filename).stem}_failure.jpg"
            cv2.imwrite(str(review_path), overlay)
            review_count += 1

    gradcam.remove_hooks()
    field_accuracy = n_correct / max(n_total, 1)
    print(f"\n[runner] PlantDoc field accuracy: {field_accuracy:.4f} ({n_correct}/{n_total})")
    print(f"[runner] Skipped {n_skipped_unmapped} images with no disease-specific PlantDoc mapping.")

    report_path = review_dir / "plantdoc_predictions.csv"
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "true_label", "predicted_label", "confidence", "top_3"])
        writer.writeheader()
        writer.writerows(evaluation_rows)

    attention_path = review_dir / "gradcam_attention_metrics.csv"
    with open(attention_path, "w", newline="", encoding="utf-8") as f:
        fields = ["filename", "true_label", "predicted_label", "confidence", "iou",
                  "pointing_game_hit", "bbox", "image_width", "image_height"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(attention_rows)
    with open(review_dir / "gradcam_attention_metrics.json", "w", encoding="utf-8") as f:
        json.dump(attention_rows, f, indent=2)

    labels = sorted(set(true_labels) | set(predicted_labels))
    cm = confusion_matrix(true_labels, predicted_labels, labels=labels).tolist()
    cm_payload = {"labels": labels, "matrix": cm, "num_images": n_total}
    cm_json_path = review_dir / "confusion_matrix.json"
    with open(cm_json_path, "w", encoding="utf-8") as f:
        json.dump(cm_payload, f, indent=2)
    np.savetxt(review_dir / "confusion_matrix.csv", np.asarray(cm, dtype=int), delimiter=",", fmt="%d")
    print(f"[runner] Per-image report → {report_path}")
    print(f"[runner] Grad-CAM metrics → {attention_path}")
    print(f"[runner] Confusion matrix → {cm_json_path}")
    print(f"[runner] Grad-CAM failure review images → {review_dir} ({review_count} files)")

    # --- Pattern Clusterer ---
    clusterer = PatternClusterer(total_images=n_total)
    patterns = clusterer.cluster(mistake_records)

    # --- Weakness Profiler ---
    profiler = WeaknessProfiler(
        undertrained_threshold=mistake_cfg.get("undertrained_threshold", 50),
        genuinely_hard_urgency=weakness_cfg.get("genuinely_hard_urgency", 0.25),
    )
    ranked = profiler.profile(patterns)
    profiler.save(ranked, config["paths"]["weakness_profile"])

    # Summary
    n_mistakes = sum(1 for r in mistake_records if r["is_mistake"])
    causes = [r["cause"] for r in mistake_records if r["is_mistake"]]
    summary = {
        "field_accuracy": round(field_accuracy, 4),
        "total_images": n_total,
        "correct": n_correct,
        "mistakes": n_mistakes,
        "shortcut_learning": causes.count("shortcut_learning"),
        "undertrained": causes.count("undertrained"),
        "genuinely_hard": causes.count("genuinely_hard"),
        "weakness_profile_path": config["paths"]["weakness_profile"],
    }
    print("\n[runner] Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="EDM Test Suite Runner (KDM-analog)")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--plantdoc", default="data/raw/PlantDoc")
    p.add_argument("--checkpoint", default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    project_root = Path(args.config).resolve().parent.parent
    with open(args.config) as f:
        cfg = resolve_config_paths(yaml.safe_load(f), project_root)
    ckpt = args.checkpoint or cfg["paths"]["checkpoint_best"]
    plantdoc_dir = Path(args.plantdoc)
    if not plantdoc_dir.is_absolute():
        plantdoc_dir = project_root / plantdoc_dir
    run(cfg, plantdoc_dir=str(plantdoc_dir), checkpoint_path=ckpt)
