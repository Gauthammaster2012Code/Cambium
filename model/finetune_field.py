"""Fine-tune the lab checkpoint on mapped PlantDoc TRAIN images only."""
import argparse
import csv
import json
import random
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

# Allow direct execution from the project root:
#   python model/finetune_field.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.architecture import build_model, load_checkpoint
from config.runtime import resolve_config_paths


class PlantDocDataset(Dataset):
    """Mapped PlantDoc TRAIN samples, cropped from their annotation boxes."""
    def __init__(self, root, csv_path, label_map, class_to_idx, transform, split="TRAIN"):
        self.root, self.transform = Path(root), transform
        self.samples = []
        grouped = {}
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                disease_id = label_map.get(row.get("class", "").strip(), "")
                if not disease_id or disease_id.startswith("unmapped_") or disease_id not in class_to_idx:
                    continue
                name = row.get("filename", "").strip()
                try:
                    box = tuple(int(float(row[k])) for k in ("xmin", "ymin", "xmax", "ymax"))
                except (KeyError, TypeError, ValueError):
                    box = None
                grouped.setdefault(name, (disease_id, box))
        self.samples = [(self.root / name, class_to_idx[label], box, split, name)
                        for name, (label, box) in grouped.items() if (self.root / name).exists()]

    def __len__(self): return len(self.samples)

    def __getitem__(self, index):
        path, label, box, domain, name = self.samples[index]
        image = Image.open(path).convert("RGB")
        if box:
            left, top, right, bottom = box
            left, top = max(0, left), max(0, top)
            right, bottom = min(image.width, right), min(image.height, bottom)
            if right > left and bottom > top:
                image = image.crop((left, top, right, bottom))
        return self.transform(image), label


class LabDataset(Dataset):
    def __init__(self, root, transform, class_to_idx=None):
        from torchvision.datasets import ImageFolder
        self.dataset = ImageFolder(root, transform=transform)
        self.class_to_idx = class_to_idx or self.dataset.class_to_idx
        self.target_indices = [self.class_to_idx[name] for name in self.dataset.classes]
        self.domain = "lab"
    def __len__(self): return len(self.dataset)
    def __getitem__(self, i):
        image, local_label = self.dataset[i]
        return image, self.target_indices[local_label], self.domain


class MixedDomainDataset(Dataset):
    def __init__(self, lab, field): self.lab, self.field = lab, field
    def __len__(self): return len(self.lab) + len(self.field)
    def __getitem__(self, i): return self.lab[i] if i < len(self.lab) else (*self.field[i-len(self.lab)][:2], "field")

class TransformSubset(Dataset):
    def __init__(self, subset, transform): self.subset, self.transform = subset, transform
    def __len__(self): return len(self.subset)
    def __getitem__(self, i):
        path, label, box, _domain, _name = self.subset.dataset.samples[self.subset.indices[i]]
        image = Image.open(path).convert("RGB")
        if box:
            l, t, r, b = box
            l, t = max(0, l), max(0, t)
            r, b = min(image.width, r), min(image.height, b)
            if r > l and b > t: image = image.crop((l, t, r, b))
        return self.transform(image), label


def main(config_path, plantdoc_dir, checkpoint, output, epochs, lr, from_scratch=False, freeze_backbone_epochs=2, hard_dir=None):
    root = Path(config_path).resolve().parent.parent
    with open(config_path, encoding="utf-8") as f:
        config = resolve_config_paths(yaml.safe_load(f), root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(config["paths"]["class_map"], encoding="utf-8") as f:
        class_map = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    with open(root / "data" / "plantdoc_class_map.json", encoding="utf-8") as f:
        plantdoc_map = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    if checkpoint and not from_scratch:
        state = torch.load(checkpoint, map_location=device)
        class_to_idx = state["class_to_idx"]
    else:
        from torchvision.datasets import ImageFolder
        class_to_idx = ImageFolder(config["paths"]["data_merged"]).class_to_idx
    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=.35, contrast=.35, saturation=.35, hue=.08),
        transforms.RandomRotation(15), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    field_all = PlantDocDataset(Path(plantdoc_dir) / "TRAIN", Path(plantdoc_dir) / "train_labels.csv",
                                plantdoc_map, class_to_idx, tf_train)
    if len(field_all) < 2:
        raise RuntimeError("No mapped PlantDoc TRAIN images found for field adaptation.")
    indices = torch.randperm(len(field_all), generator=torch.Generator().manual_seed(42)).tolist()
    n_val = max(1, int(len(indices) * .2)); field_train = Subset(field_all, indices[n_val:])
    field_val = TransformSubset(Subset(field_all, indices[:n_val]), tf_val)
    lab = LabDataset(config["paths"]["data_merged"], tf_train)
    lab_val = LabDataset(config["paths"]["data_merged"], tf_val)
    # Stratify the lab validation set by class. The previous implementation
    # reused PlantDoc indices, which made validation mostly one ImageFolder
    # class and produced an uninformative 1.0 lab accuracy.
    targets = list(lab.dataset.targets)
    by_class = {}
    for index, target in enumerate(targets):
        by_class.setdefault(target, []).append(index)
    split_rng = random.Random(42)
    lab_valid_indices, lab_train_indices = [], []
    for class_indices in by_class.values():
        split_rng.shuffle(class_indices)
        n_class_val = max(1, int(len(class_indices) * 0.2))
        lab_valid_indices.extend(class_indices[:n_class_val])
        lab_train_indices.extend(class_indices[n_class_val:])
    hard_sets = [lab]
    if hard_dir:
        for hard_root in str(hard_dir).split(","):
            hard_path = Path(hard_root.strip())
            if hard_path.exists():
                hard = LabDataset(hard_path, tf_train, class_to_idx)
                hard_sets.append(hard)
                print(f"[finetune] Added labeled hard-example augmentations: {len(hard)} from {hard_path}")
    if len(hard_sets) > 1:
        lab = ConcatDataset(hard_sets)
    lab_train = Subset(lab, lab_train_indices)
    lab_valid = Subset(lab_val, lab_valid_indices)
    train_ds = MixedDomainDataset(lab_train, field_train)
    # Equal domain probability, despite the lab corpus being much larger.
    weights = ([0.5 / max(len(lab_train), 1)] * len(lab_train) +
               [0.5 / max(len(field_train), 1)] * len(field_train))
    sampler = WeightedRandomSampler(weights, num_samples=max(len(lab_train), len(field_train)) * 2,
                                    replacement=True)
    workers = config["dataset"].get("num_workers", 8)
    batch_size = config["training"].get("batch_size", 32)
    loader_args = {"num_workers": workers, "pin_memory": device.type == "cuda"}
    if workers: loader_args.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, **loader_args)

    # Eval loaders only run one short pass per epoch, so they don't need the
    # same persistent 8-worker pool as train_loader. Keeping them on the same
    # loader_args meant 24 total spawned worker processes on Windows (spawn,
    # not fork), each reimporting torch/numpy/sklearn and grabbing its own
    # OpenBLAS thread pool -> RAM exhaustion right after epoch 1's training
    # loop finishes and evaluate_metrics() kicks in.
    eval_loader_args = {"num_workers": 2, "pin_memory": device.type == "cuda"}
    lab_loader = DataLoader(lab_valid, batch_size=batch_size, shuffle=False, **eval_loader_args)
    field_loader = DataLoader(field_val, batch_size=batch_size, shuffle=False, **eval_loader_args)
    model = build_model(
        len(class_to_idx), dropout=config["model"]["dropout"],
        pretrained=bool(from_scratch and config["model"].get("pretrained", True)),
    ).to(device)
    if checkpoint and not from_scratch:
        load_checkpoint(model, checkpoint, str(device))
    # Keep the backbone frozen for the requested freeze period.  If the
    # period covers the whole run, the classifier head is the only trainable
    # component throughout fine-tuning.
    if not from_scratch and freeze_backbone_epochs > 0:
        for parameter in model.backbone.features.parameters():
            parameter.requires_grad = False
        print(f"[finetune] Frozen backbone for first {freeze_backbone_epochs} epoch(s); classifier head remains trainable.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, stale = -1.0, 0
    generation_log = []
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    print(f"[finetune] Device: {device}; mapped TRAIN images: {len(field_all)}; lab images: {len(lab)}")
    for epoch in range(1, epochs + 1):
        if epoch == freeze_backbone_epochs + 1 and freeze_backbone_epochs < epochs and not from_scratch:
            for parameter in model.backbone.features.parameters():
                parameter.requires_grad = True
            print("[finetune] Unfroze backbone for low-learning-rate domain adaptation.")
        model.train(); correct = total = 0; loss_sum = 0.0
        for x, y, _domain in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} train"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            loss_sum += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); total += len(y)
        def evaluate_metrics(loader):
            ys, preds, probs = [], [], []; loss_total = 0.0
            with torch.no_grad():
                for x, y, *_ in loader:
                    logits = model(x.to(device)); loss_total += criterion(logits, y.to(device)).item() * len(y); p = torch.softmax(logits, dim=1).cpu()
                    ys.extend(y.tolist()); preds.extend(p.argmax(1).tolist()); probs.append(p)
            p_all = torch.cat(probs) if probs else torch.empty((0, len(class_to_idx)))
            conf = p_all.max(1).values if len(p_all) else torch.empty(0)
            result = {
                "accuracy": accuracy_score(ys, preds) if ys else 0.0,
                "loss": loss_total / max(len(ys), 1),
                "macro_f1": f1_score(ys, preds, average="macro", zero_division=0) if ys else 0.0,
                "top3_accuracy": sum(y in p_all[i].topk(min(3, p_all.shape[1])).indices.tolist() for i, y in enumerate(ys)) / max(len(ys), 1),
                "per_class": classification_report(ys, preds, labels=list(range(len(class_to_idx))), output_dict=True, zero_division=0) if ys else {},
                "confusion_matrix": confusion_matrix(ys, preds, labels=list(range(len(class_to_idx)))).tolist() if ys else [],
                "abstention": {str(t): {"coverage": float((conf >= t).float().mean()), "accepted_accuracy": float((torch.tensor([preds[i] == ys[i] for i in range(len(ys))])[conf >= t].float().mean()) if (len(ys) and (conf >= t).any()) else 0.0)} for t in (0.5, 0.7, 0.9)},
                "high_confidence_failures": int(sum((preds[i] != ys[i]) and conf[i] >= 0.9 for i in range(len(ys)))),
            }
            return result
        model.eval(); lab_metrics, field_metrics = evaluate_metrics(lab_loader), evaluate_metrics(field_loader)
        lab_acc, field_acc = lab_metrics["accuracy"], field_metrics["accuracy"]
        scheduler.step()
        score = .5 * (lab_acc + field_acc)
        generation_log.append({"epoch": epoch, "lab": lab_metrics, "field": field_metrics, "balanced_score": score})
        with open(Path(output).with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump({"checkpoint": output, "epochs": generation_log}, f, indent=2)
        print(f"[finetune] epoch={epoch} lab_acc={lab_acc:.4f} field_acc={field_acc:.4f} balanced_score={score:.4f}")
        if score > best:
            best, stale = score, 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_acc": score,
                        "lab_accuracy": lab_acc, "field_accuracy": field_acc, "balanced_score": score,
                        "num_classes": len(class_to_idx), "class_to_idx": class_to_idx}, output)
        else: stale += 1
        if stale >= 3: break
    print(f"[finetune] Best balanced validation score: {best:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--plantdoc", default="data/raw/PlantDoc")
    p.add_argument("--checkpoint", default="model/checkpoints/best_model.pth")
    p.add_argument("--output", default="model/checkpoints/field_adapted_best_model.pth")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--from-scratch", action="store_true",
                   help="Train the mixed-domain model from ImageNet initialization instead of a project checkpoint.")
    p.add_argument("--freeze-backbone-epochs", type=int, default=3,
                   help="Freeze MobileNetV2 feature layers for this many epochs before unfreezing (default: 3). Set >= epochs to keep frozen for the full run.")
    p.add_argument("--hard-dir", default="data/augmented_hard",
                   help="Labeled augmentations generated from merged training images; never point this at PlantDoc TEST.")
    a = p.parse_args()
    main(a.config, a.plantdoc, a.checkpoint, a.output, a.epochs, a.lr, a.from_scratch, a.freeze_backbone_epochs, a.hard_dir)
