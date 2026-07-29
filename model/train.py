"""
model/train.py
~~~~~~~~~~~~~~
Training loop for the AI Plant Disease Detector.

Key design constraints:
  - Loss: nn.CrossEntropyLoss() on raw logits — do NOT apply softmax before loss.
  - AMP: torch.amp.GradScaler('cuda') + torch.autocast(device_type='cuda') [PyTorch 2.x API].
  - Saves best checkpoint by validation accuracy to config.paths.checkpoint_best.
  - Logs per-epoch train/val loss + accuracy to config.paths.training_log.

CLI usage:
    python model/train.py --config config/config.yaml
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset, WeightedRandomSampler
from torchvision import datasets, transforms
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import yaml

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from model.architecture import build_model, WeightsNotFoundError
from config.runtime import resolve_config_paths


# ---------------------------------------------------------------------------
# Data transforms
# ---------------------------------------------------------------------------

def get_transforms(image_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.15)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimiser, scaler, device, use_amp=False):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimiser.zero_grad(set_to_none=True)

        # Mixed precision forward pass
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)            # raw logits
            loss = criterion(logits, labels)  # CrossEntropyLoss handles log-softmax internally

        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    if total == 0:
        raise ValueError("Training split is empty; add images or reduce dataset.val_split.")
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            logits = model(images)
            loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    if total == 0:
        raise ValueError("Validation split is empty; add images or reduce dataset.val_split.")
    return running_loss / total, correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train(config: dict):
    torch.manual_seed(config["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device: {device}")

    # --- Dataset ---
    image_size = config["dataset"]["image_size"]
    train_tf, val_tf = get_transforms(image_size)

    data_dir = config["paths"]["data_merged"]
    if not Path(data_dir).exists():
        raise FileNotFoundError(
            f"Merged dataset not found at {data_dir}.\n"
            f"Run: python data/pipeline.py --source-dirs <dirs> --output-dir {data_dir}"
        )

    full_dataset = datasets.ImageFolder(data_dir, transform=train_tf)
    num_classes = len(full_dataset.classes)
    if num_classes < 2:
        raise ValueError(f"Need at least 2 disease classes, found {num_classes} in {data_dir}.")
    if len(full_dataset) < 2:
        raise ValueError(f"Need at least 2 images to create train/validation splits, found {len(full_dataset)}.")
    print(f"[train] {num_classes} classes, {len(full_dataset)} total images")

    # Save class index mapping for inference
    idx_to_class = {v: k for k, v in full_dataset.class_to_idx.items()}
    map_path = Path(config["paths"]["checkpoint_dir"]) / "idx_to_class.json"
    map_path.parent.mkdir(parents=True, exist_ok=True)
    with open(map_path, "w") as f:
        json.dump(idx_to_class, f, indent=2)
    print(f"[train] idx_to_class saved → {map_path}")

    # Train / val split
    val_frac = config["dataset"]["val_split"]
    if not 0 < val_frac < 1:
        raise ValueError(f"dataset.val_split must be between 0 and 1, got {val_frac}.")
    n_val = max(1, int(len(full_dataset) * val_frac))
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(config["training"]["seed"])
    )
    val_ds.dataset = datasets.ImageFolder(data_dir, transform=val_tf)

    num_workers = config["dataset"]["num_workers"]
    batch_size = config["training"]["batch_size"]
    loader_options = {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_options.update({"persistent_workers": True, "prefetch_factor": 4})
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              **loader_options)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            **loader_options)

    # --- Model ---
    model = build_model(
        num_classes=num_classes,
        dropout=config["model"]["dropout"],
        pretrained=config["model"]["pretrained"],
    ).to(device)

    # --- Loss, optimiser, scheduler ---
    criterion = nn.CrossEntropyLoss()          # operates on raw logits — correct
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=config["training"]["epochs"]
    )

    # PyTorch 2.x AMP API
    use_amp = config["training"]["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else torch.amp.GradScaler("cpu", enabled=False)

    # --- Training loop ---
    best_val_acc = 0.0
    epochs_without_improvement = 0
    patience = config["training"].get("early_stopping_patience")
    save_every = config["training"].get("save_every")
    log: list[dict] = []
    epochs = config["training"]["epochs"]
    ckpt_path = config["paths"]["checkpoint_best"]

    print(f"[train] Starting training for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimiser, scaler, device, use_amp)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "learning_rate": optimiser.param_groups[0]["lr"],
            "elapsed_s": round(elapsed, 1),
        }
        log.append(entry)
        print(f"  Epoch {epoch:03d}/{epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "num_classes": num_classes,
                "class_to_idx": full_dataset.class_to_idx,
            }, ckpt_path)
            print(f"    ✓ New best val_acc={val_acc:.4f} — checkpoint saved")
        else:
            epochs_without_improvement += 1

        if save_every and epoch % save_every == 0:
            periodic_path = Path(config["paths"]["checkpoint_dir"]) / f"checkpoint_epoch_{epoch:03d}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "num_classes": num_classes,
                "class_to_idx": full_dataset.class_to_idx,
            }, periodic_path)
            print(f"    Checkpoint saved → {periodic_path}")

        if patience is not None and epochs_without_improvement >= patience:
            print(f"[train] Early stopping triggered after {patience} epochs without improvement.")
            break

    # Save training log
    log_path = config["paths"]["training_log"]
    with open(log_path, "w") as f:
        json.dump({"best_val_acc": best_val_acc, "epochs": log}, f, indent=2)
    print(f"[train] Training log → {log_path}")
    print(f"[train] Best val accuracy: {best_val_acc:.4f}")


def train_mixed_domain(config_path: str, plantdoc_dir: str, output: str):
    """Full lab + PlantDoc TRAIN retraining, owned by this training module."""
    from model.finetune_field import PlantDocDataset, LabDataset, MixedDomainDataset, TransformSubset
    root = Path(config_path).resolve().parent.parent
    with open(config_path, encoding="utf-8") as f:
        config = resolve_config_paths(yaml.safe_load(f), root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(config["paths"]["plantdoc_map"], encoding="utf-8") as f:
        plantdoc_map = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    class_to_idx = datasets.ImageFolder(config["paths"]["data_merged"]).class_to_idx
    size = config["dataset"]["image_size"]
    train_tf = transforms.Compose([transforms.RandomResizedCrop(size, scale=(.65, 1.0)), transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.ColorJitter(.35,.35,.35,.08), transforms.RandomRotation(15), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    val_tf = transforms.Compose([transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    field = PlantDocDataset(Path(plantdoc_dir) / "TRAIN", Path(plantdoc_dir) / "train_labels.csv", plantdoc_map, class_to_idx, train_tf)
    if len(field) < 2: raise RuntimeError("No mapped PlantDoc TRAIN images found.")
    seed = config["training"]["seed"]
    field_order = torch.randperm(len(field), generator=torch.Generator().manual_seed(seed)).tolist()
    f_val_n = max(1, int(len(field_order) * config["dataset"]["val_split"]))
    field_train, field_val = Subset(field, field_order[f_val_n:]), TransformSubset(Subset(field, field_order[:f_val_n]), val_tf)
    lab_train_base, lab_val_base = LabDataset(config["paths"]["data_merged"], train_tf), LabDataset(config["paths"]["data_merged"], val_tf)
    lab_order = torch.randperm(len(lab_train_base), generator=torch.Generator().manual_seed(seed)).tolist()
    l_val_n = max(1, int(len(lab_order) * config["dataset"]["val_split"]))
    lab_train, lab_val = Subset(lab_train_base, lab_order[l_val_n:]), Subset(lab_val_base, lab_order[:l_val_n])
    mixed = MixedDomainDataset(lab_train, field_train)
    weights = [0.5 / len(lab_train)] * len(lab_train) + [0.5 / len(field_train)] * len(field_train)
    sampler = WeightedRandomSampler(weights, num_samples=max(len(lab_train), len(field_train)) * 2, replacement=True)
    opts = {"num_workers": config["dataset"]["num_workers"], "pin_memory": device.type == "cuda"}
    if opts["num_workers"]: opts.update(persistent_workers=True, prefetch_factor=2)
    bs = config["training"]["batch_size"]
    train_loader = DataLoader(mixed, batch_size=bs, sampler=sampler, **opts)
    lab_loader, field_loader = DataLoader(lab_val, batch_size=bs, **opts), DataLoader(field_val, batch_size=bs, **opts)
    model = build_model(len(class_to_idx), dropout=config["model"]["dropout"], pretrained=config["model"]["pretrained"]).to(device)
    criterion, optimizer = nn.CrossEntropyLoss(), torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"], weight_decay=config["training"]["weight_decay"])
    epochs = config["training"]["epochs"]; scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); best, stale, log = -1.0, 0, []
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    def validate(loader):
        ys, ps, probs = [], [], []; loss_total = 0.0
        model.eval()
        with torch.no_grad():
            for x, y, *_ in loader:
                logits = model(x.to(device)); loss_total += criterion(logits, y.to(device)).item() * len(y); p = torch.softmax(logits, 1).cpu()
                ys += y.tolist(); ps += p.argmax(1).tolist(); probs.append(p)
        p = torch.cat(probs); conf = p.max(1).values
        return {"loss": loss_total / len(ys), "accuracy": accuracy_score(ys, ps), "macro_f1": f1_score(ys, ps, average="macro", zero_division=0), "top3_accuracy": sum(y in p[i].topk(min(3, p.shape[1])).indices.tolist() for i,y in enumerate(ys))/len(ys), "per_class": classification_report(ys, ps, labels=list(range(len(class_to_idx))), output_dict=True, zero_division=0), "confusion_matrix": confusion_matrix(ys, ps, labels=list(range(len(class_to_idx)))).tolist(), "abstention": {str(t): {"coverage": float((conf >= t).float().mean()), "accepted_accuracy": float(torch.tensor([ps[i] == ys[i] for i in range(len(ys))])[conf >= t].float().mean()) if (conf >= t).any() else 0.0} for t in (.5,.7,.9)}, "high_confidence_failures": int(sum(ps[i] != ys[i] and conf[i] >= .9 for i in range(len(ys))))}
    print(f"[train] mixed retraining on {len(lab_train)} lab and {len(field_train)} field images")
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} train"):
            optimizer.zero_grad(set_to_none=True); x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"): loss = criterion(model(x), y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        lab_report, field_report = validate(lab_loader), validate(field_loader); score = .5 * (lab_report["accuracy"] + field_report["accuracy"]); scheduler.step()
        log.append({"epoch": epoch, "lab": lab_report, "field": field_report, "balanced_score": score})
        with open(Path(output).with_suffix(".json"), "w", encoding="utf-8") as f: json.dump({"checkpoint": output, "epochs": log}, f, indent=2)
        print(f"[train] epoch={epoch} lab_acc={lab_report['accuracy']:.4f} field_acc={field_report['accuracy']:.4f} balanced_score={score:.4f}")
        if score > best:
            best, stale = score, 0; torch.save({"epoch":epoch,"model_state_dict":model.state_dict(),"val_acc":score,"lab_accuracy":lab_report["accuracy"],"field_accuracy":field_report["accuracy"],"balanced_score":score,"num_classes":len(class_to_idx),"class_to_idx":class_to_idx}, output)
        else: stale += 1
        if stale >= config["training"].get("early_stopping_patience", 5): break


def _parse_args():
    p = argparse.ArgumentParser(description="Train the Plant Disease Detector")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--mixed-domain", action="store_true",
                   help="Retrain from ImageNet initialization on balanced lab + PlantDoc TRAIN data.")
    p.add_argument("--plantdoc", default=None, help="PlantDoc root (used with --mixed-domain).")
    p.add_argument("--output", default="model/checkpoints/balanced_full_retrain.pth")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.mixed_domain:
        train_mixed_domain(args.config, args.plantdoc or "data/raw/PlantDoc", args.output)
        raise SystemExit(0)
    with open(args.config) as f:
        cfg = resolve_config_paths(yaml.safe_load(f), Path(args.config).resolve().parent.parent)
    train(cfg)
