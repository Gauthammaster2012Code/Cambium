"""
model/evaluate.py
~~~~~~~~~~~~~~~~~
Evaluates a trained checkpoint on the lab validation split and writes
model/eval_results.json with accuracy, per-class precision/recall, and
a confusion matrix.

CLI usage:
    python model/evaluate.py --config config/config.yaml \\
                              --checkpoint model/checkpoints/best_model.pth
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.architecture import build_model, load_checkpoint
from config.runtime import resolve_config_paths


def get_val_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.15)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def run_evaluation(config: dict, checkpoint_path: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = config["dataset"]["image_size"]

    # --- Dataset ---
    data_dir = config["paths"]["data_merged"]
    full_dataset = datasets.ImageFolder(data_dir, transform=get_val_transform(image_size))
    num_classes = len(full_dataset.classes)
    class_names = full_dataset.classes

    val_frac = config["dataset"]["val_split"]
    n_val = int(len(full_dataset) * val_frac)
    n_train = len(full_dataset) - n_val
    _, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(config["training"]["seed"])
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["dataset"]["num_workers"],
    )

    # --- Model ---
    model = build_model(num_classes=num_classes, pretrained=False).to(device)
    load_checkpoint(model, checkpoint_path, device=str(device))
    model.eval()
    print(f"[evaluate] Loaded checkpoint: {checkpoint_path}")

    # --- Inference ---
    all_preds: list[int] = []
    all_labels: list[int] = []
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    n = 0

    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        n += images.size(0)

    # --- Metrics ---
    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds).tolist()

    results = {
        "checkpoint": checkpoint_path,
        "num_classes": num_classes,
        "num_val_images": n,
        "val_accuracy": round(acc, 4),
        "val_loss": round(total_loss / n, 4),
        "per_class_report": report,
        "confusion_matrix": cm,
        "class_names": class_names,
    }

    output_path = config["paths"]["eval_results"]
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[evaluate] Val accuracy : {acc:.4f}")
    print(f"[evaluate] Val loss     : {total_loss/n:.4f}")
    print(f"[evaluate] Results      → {output_path}")
    return results


def _parse_args():
    p = argparse.ArgumentParser(description="Evaluate Plant Disease Detector checkpoint")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--checkpoint", default=None,
                   help="Override checkpoint path (default: config.paths.checkpoint_best)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    with open(args.config) as f:
        cfg = resolve_config_paths(yaml.safe_load(f), Path(args.config).resolve().parent.parent)
    ckpt = args.checkpoint or cfg["paths"]["checkpoint_best"]
    run_evaluation(cfg, ckpt)
