# AI Plant Disease Detector with Explainable Diagnosis Module (EDM)

> Competition: Home Scientist 2026 (Puthiya Thalaimurai) — Sustainable Agriculture & Agritechnology
> Venue: District prelims → State finals at IIT Madras | Registration deadline: 13 Aug 2026

---

## Overview

An image-based plant disease diagnosis system that:
1. **Classifies** leaf photos via a MobileNetV2 CNN (MobileNetV2, fine-tuned on PlantVillage + augmented datasets)
2. **Explains** *why* via Grad-CAM++ heatmaps + rule-based Symptom Translator + Differential Reasoner
3. **Audits** model failures via the Explainable Diagnosis Module (EDM) — an offline test suite that classifies every misprediction as `shortcut_learning`, `genuinely_hard`, or `undertrained`, producing `weakness_profile.json`

The EDM is architecturally modeled on the Knowledge Discovery Module (KDM) built for the Reaper chess engine. Both pipelines detect model mistakes, cluster them into patterns, classify root cause, and feed that back into improving the system.

---

## Architecture

```
Data Pipeline (PlantVillage + New Plant Diseases + MultiplePlantDiseases → ~100k images)
    │
    ▼
Prediction Engine (MobileNetV2, raw logits, 224×224)
    │
    ├── INFERENCE PATH (live, farmer-facing)
    │       VisualEvidenceExtractor (Grad-CAM++)
    │       SymptomTranslator (HSV + contour rules)
    │       DifferentialReasoner (confusion-pair table)
    │       ExplanationJSON + TreatmentLookup
    │       WebUI
    │
    └── TEST PATH (offline, PlantDoc held-out set)
            VisualEvidenceExtractor (same hook, batched)
            AttentionAuditor (IoU + Pointing Game vs PlantDoc bboxes)
            MistakeDetector (priority: undertrained → shortcut → genuine)
            PatternClusterer
            WeaknessProfiler → weakness_profile.json
```

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download datasets (not included in repo)
#    Use the provided script -- it clones GitHub sources directly and uses
#    the Kaggle CLI for Kaggle sources (skips gracefully if Kaggle CLI/creds
#    aren't set up, and tells you what's missing at the end):
powershell -ExecutionPolicy Bypass -File scripts\download_datasets.ps1
#
#    See `scripts\download_datasets.ps1 -List` for the full dataset catalog,
#    or pass -IncludePest to also grab the Section 12.3 pest stretch-goal sets.
#
#    Expected layout after running it:
#      data/raw/NewPlantDiseasesDataset/train/  data/raw/NewPlantDiseasesDataset/valid/
#      data/raw/MultiplePlantDiseases/
#      data/raw/PlantDoc/TRAIN/  data/raw/PlantDoc/TEST/
#      data/raw/PlantDoc/train_labels.csv   (TF OD CSV: filename,class,xmin,ymin,xmax,ymax)
#      data/raw/PlantDoc/test_labels.csv
```

---

## Datasets

Run `scripts\download_datasets.ps1` (see Setup above) rather than downloading these by hand. Catalog as of 2026-07-19:

| Dataset | Source | Type | In scope by default |
|---|---|---|---|
| New Plant Diseases Dataset | `kaggle:vipoooool/new-plant-diseases-dataset` | Kaggle | Yes |
| MultiplePlantDiseases | `kaggle:samareshkumar/multipleplantdiseases` | Kaggle | Yes |
| PlantDoc (Object Detection release) | `github:pratikkayal/PlantDoc-Object-Detection-Dataset` | GitHub | Yes |
| PlantVillage (original) | `kaggle:emmarex/plantdisease` | Kaggle | Optional (superset above is what pipeline.py targets) |
| Crop Pest and Disease Dataset | `kaggle:irakozekelly/crop-pest-and-disease-dataset` | Kaggle | Only with `-IncludePest` |
| Agricultural Pests Image Dataset | `kaggle:vencerlanz09/agricultural-pests-image-dataset` | Kaggle | Only with `-IncludePest` |
| IP102 | `github:xpwu95/IP102` | GitHub (code/labels only) | Only with `-IncludePest`, images need manual Google Drive step -- see script output |

**Correction versus this spec's own Section 14 reference:** the PlantDoc link listed there (`github.com/pratikkayal/PlantDoc-Dataset`) is the *cropped, classification-only* release. `edm/test_suite/runner.py` needs `train_labels.csv` / `test_labels.csv` with real bounding boxes for the Attention Auditor -- that lives in a separate repo, `pratikkayal/PlantDoc-Object-Detection-Dataset`, which is what the script actually clones.

The Kaggle CLI requires a free API token: Kaggle account → Settings → API → Create New Token → save as `%USERPROFILE%\.kaggle\kaggle.json`. If the CLI or token isn't set up, the script skips those datasets and tells you exactly what's missing rather than failing silently.

---

## Workflow

### 1 — Merge datasets and build class map
```bash
python data/pipeline.py --source-dirs data/raw/train data/raw/valid \
                         --output-dir data/merged \
                         --plantdoc-dir data/raw/PlantDoc
```
Outputs: `data/class_map.json`, `data/plantdoc_class_map.json`, `data/merged/` image tree.

### 2 — Train
```bash
python model/train.py --config config/config.yaml
```
Saves best checkpoint to `model/checkpoints/best_model.pth`.
Logs per-epoch train/val loss + accuracy to `model/training_log.json`.

### 3 — Evaluate (lab split)
```bash
python model/evaluate.py --config config/config.yaml \
                          --checkpoint model/checkpoints/best_model.pth
```
Writes `model/eval_results.json`.

### 4 — Run EDM test suite (PlantDoc field-condition audit)
```bash
python edm/test_suite/runner.py --config config/config.yaml \
                                 --plantdoc data/raw/PlantDoc \
                                 --checkpoint model/checkpoints/best_model.pth
```
Writes `edm/test_suite/weakness_profile.json`.

### 5 — Start web demo
```bash
python app/app.py
# → http://localhost:5000
```

---

## Running Tests
```bash
pytest tests/ -v
```
All tests pass on the scaffold using a randomly-initialised MobileNetV2 (no trained weights needed).

### Import smoke-tests
```bash
python -c "from edm.gradcam import GradCAMPlusPlus; print('EDM OK')"
python -c "from edm.test_suite.mistake_detector import MistakeDetector; print('KDM OK')"
python -c "from app.app import app; print('Flask OK')"
```

---

## Crop Priority

| Crop | Dataset coverage | Tamil Nadu relevance | Priority |
|---|---|---|---|
| Tomato | Strong (all datasets) | Strong (Thanjavur, Dindigul horticulture) | **1st** |
| Corn/Maize | Strong | Moderate (rice-fallow rotation) | **2nd** |
| Pepper/Capsicum | Moderate | Moderate (chilli cash crop) | **3rd** |
| Potato | Strong in datasets | Weak (Nilgiris only) | Deprioritised |

---

## Key Design Decisions

- **Raw logits, no final activation**: `model/architecture.py` head is `Dropout → Linear` only. CrossEntropyLoss handles log-softmax internally. Grad-CAM backprops from the raw logit score, not softmax output (which saturates gradients).
- **Cause-aware priority**: `priority = frequency × urgency(cause)` where urgency is `(1-avg_iou)` for shortcut, `(1-count/threshold)` for undertrained, and `0.25` fixed for genuinely_hard.
- **LeafGate**: HSV greenness check before classifier; non-leaf images get `confidence_flag=non_leaf_input` before the model even runs. Hue bounds are OpenCV H-channel units (0-179), matching `SymptomTranslator`'s own leaf-segmentation band -- not true 0-360 degrees (a prior version divided config values by 2 under that wrong assumption, which rejected genuinely healthy dark-green leaves; fixed, see `tests/test_leaf_gate.py`).
- **Wired fallback**: `app.js` wraps `/predict` with a 30-second timeout, auto-falls back to `/precomputed/<case_id>` on failure, shows amber "Demo mode" banner. Heatmap is rendered client-side on a `<canvas>` from `hot_regions` bounding boxes (not a server-rendered image), so the demo works identically for live and precomputed/fallback cases.

---

## Milestones

- [x] M0: Scaffold (this repo)
- [ ] M1: Data pipeline — merge datasets, build class_map.json
- [ ] M2: Baseline classifier — MobileNetV2, ~95% val accuracy
- [ ] M3: Grad-CAM++ integration — verify heatmaps on known-correct predictions
- [ ] M4: Symptom Translator + Differential Reasoner
- [ ] M5: Attention Auditor + EDM test suite → weakness_profile.json
- [ ] M6: Treatment lookup + Web UI
- [ ] M7: Report + demo polish

---

## Scope & Limitations

- Single-disease-per-image only (no multi-lesion detection).
- `LeafGate` rejects obvious non-leaf inputs (chair, hand, soil) but cannot guarantee rejection of all OOD images (e.g. green packaging).
- Grad-CAM does not run in quantised/offline inference runtimes — offline mode yields prediction+confidence only (no heatmap).
- Treatment recommendations are **informational only** and are not a substitute for advice from a qualified agronomist.
- Crop coverage is dataset-driven (Tomato, Corn, Pepper well-represented); rice/groundnut/cotton/sugarcane are an honest scope gap.
- `data/disease_vocab.json` and `data/confusion_pairs.json` (Symptom Translator + Differential Reasoner) currently cover only the Tomato/Corn/Pepper priority crops, per Section 13.2's scoping. Non-priority crops that DO have `class_map.json` + `treatment_lookup.json` entries (Apple, Grape, Potato, etc.) will fall back to a generic "no vocabulary entry" message rather than a specific symptom description if predicted -- covered by `tests/test_data_consistency.py::test_priority_crop_vocab_coverage`, which only asserts on the in-scope crops so it doesn't fail over this disclosed gap.
