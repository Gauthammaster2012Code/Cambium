# AI Plant Disease Detector with Explainable Diagnosis Module (EDM) — Technical Specification

**Status**: Draft
**Author**: Gautham (Claude-assisted)
**Created**: 2026-07-15
**Last Updated**: 2026-07-15
**Stakeholders**: Gautham (solo dev), submitting to Home Scientist 2026 (Puthiya Thalaimurai), theme: Sustainable Agriculture & Agritechnology
**Deadline**: Registration 13 Aug 2026 · District prelims → State finals at IIT Madras

---

## 1. Overview

An image-based plant disease diagnosis system that takes a farmer-submitted leaf photo, predicts the disease via a CNN classifier, and — unlike typical black-box classifiers — exposes *why* the model reached that conclusion through a dedicated Explainable Diagnosis Module (EDM). The EDM is architecturally modeled on the Knowledge Discovery Module (KDM) built for the Reaper chess engine: both pipelines detect model mistakes, cluster them into patterns, classify root cause, and feed that back into improving the system. Here the same pipeline structure serves two purposes — a farmer-facing explanation layer, and a developer-facing diagnostic test suite that finds when the model is reasoning for the wrong reasons (shortcut learning) rather than the right ones.

## 2. Background & Problem Statement

### 2.1 The Problem Farmers Actually Face (Motivation)

This project didn't start from "let's build a CNN" — it started from a real, well-documented gap in how Indian farmers currently handle crop disease:

- **Losses are large and ongoing.** Estimates put annual Indian crop losses to pests and disease at around 30% of production, valued near ₹90,000 crore a year. Globally, the FAO attributes roughly $220 billion in annual losses to plant disease alone, on top of $70 billion from insect pests, with 20-40% of crops lost to pests worldwide every year.
- **Manual diagnosis doesn't scale to India's landholding pattern.** Recognizing and classifying crop disease by eye is slow and error-prone, and gets harder because diseased regions vary in size, location, and appearance from case to case — a problem compounded in India by how fragmented individual landholdings are, making it impractical for the limited number of expert agronomists to physically inspect every farmer's field in time.
- **The gap gets filled with pesticide overuse, not correct diagnosis.** Surveys of Indian farmers show the practical result of that diagnostic gap: over half don't read or follow pesticide labels, the large majority are unaware which pesticides are restricted or banned, and many are unaware some pesticides can cause serious poisoning. Farmers in some regions have reported roughly doubling pesticide use over the years as pests grow resistant, even as harvests keep declining — a cycle where the response to an unclear diagnosis is "spray more," not "spray the right thing."
- **This has real health and economic cost beyond the crop.** Heavier, less targeted pesticide use is linked to documented health effects in farming communities (skin and neurological symptoms are commonly reported), alongside the direct economic loss from misapplied treatment and continued crop damage.
- **Early, correct detection is the lever that actually helps.** This is well-supported in the plant pathology and precision-agriculture literature, not just an assumption: a 2025 review in *PMC* notes that early detection lowers pesticide expenses precisely because farmers are less likely to spray indiscriminately once disease management can start earlier in the growth cycle. Research on imaging-based detection systems similarly frames site-specific, early diagnosis as the mechanism that enables targeted (rather than blanket) pesticide application, directly reducing both cost and ecological impact. A CABI Agriculture and Bioscience research-agenda paper representing input from 65 scientists makes the mechanism explicit: early detection and targeted action limit the need to apply pesticides or antimicrobials at large scale in the first place, since intervention can happen before a disease has spread widely enough to require broad-spectrum treatment. This is precisely where a fast, accessible, accurate diagnostic tool intervenes, rather than after the disease has already spread across a field.

This is the concrete motivation behind the project: not "can a CNN classify leaf photos," but "can we shrink the gap between symptom-onset and correct diagnosis for a farmer who currently has no fast, reliable way to know what's actually wrong with their crop" — and do it in a way the farmer can trust (Section 2.2, EDM rationale) rather than a black-box label they have no reason to believe over their own guess.

**Note on crop scope**: the disease-class priority order actually implemented (Tomato → Corn → Pepper, detailed with full reasoning in Section 13.2) was deliberately chosen to weight real Tamil Nadu cultivation relevance alongside dataset availability, not dataset availability alone — since a project motivated by this problem statement should prioritize the crops the target farmers actually grow wherever the data allows it.

### 2.2 The Black-Box / Trust Gap in Existing AI Approaches

Most student plant-disease-detection projects stop at reporting a validation accuracy number from a CNN trained on PlantVillage. This is a known weak proof point: PlantVillage images are lab-clean (uniform backgrounds, single leaf, controlled lighting), and models trained on it are documented to learn background/texture shortcuts rather than true disease morphology — accuracy collapses on real field photos. Two problems follow from this:

1. **Trust problem**: a farmer has no way to know if a prediction is reliable or a lucky guess, and no way to sanity-check a wrong diagnosis before spraying the wrong treatment.
2. **Validation problem**: a bare accuracy number does not tell the developer (or a judge) whether the model learned real symptoms or dataset artifacts.

The EDM addresses both with one underlying mechanism: surfacing *where and why* the model made its decision, at both inference time (farmer-facing) and test time (developer-facing).

## 3. Goals & Non-Goals

### Goals
- CNN classifier reaching ~95%+ validation accuracy on lab-condition data (PlantVillage-derived), trained on 100k+ images via augmentation/dataset merging.
- Grad-CAM++ based visual evidence extraction, attached to the same trained classifier (no second model).
- Human-readable explanation output per prediction: evidence region, visual signature, differential reasoning against runner-up classes.
- A held-out field-condition test suite (PlantDoc) used to measure real-world generalization, not just lab accuracy.
- An Attention Auditor pipeline that quantitatively classifies each misprediction as `shortcut_learning`, `undertrained`, or `genuinely_hard`, producing a weakness_profile.json analogous to Reaper's KDM output.
- A treatment/medicine recommendation layer keyed off predicted disease class.
- A working demo (web upload interface) usable live at IIT Madras finals, with a precomputed fallback set.
- A clear write-up narrative: report both lab accuracy and field accuracy, and quantify how many errors are shortcut-driven vs genuinely hard — this is the standout result, not the raw accuracy number.

### Non-Goals
- Not building a second deep model to "explain" the first model (translation layer stays rule-based/statistical, not learned, for this iteration).
- Not doing on-device/mobile deployment (phone app) — web demo only, given the 4-week timeline.
- Not doing multi-disease-per-image detection (single dominant disease per leaf photo only).
- Not doing closed-loop automatic retraining during the competition window — the fix loop (Section 5.2, retraining) is documented as future work / one manual pass if time allows, not a live automated system.
- Not building real-time video/live camera disease tracking — single photo upload only.
- Treatment recommendations are informational only, not a substitute for agronomist/veterinary-equivalent advice — this should be stated explicitly in the demo/report as a scope boundary.

## 4. Use Cases

### Persona: Farmer / end user (demo persona)
- **Primary**: Uploads a leaf photo → sees predicted disease, confidence, and a plain-language explanation with heatmap overlay → sees recommended treatment.
- **Edge case**: Uploads a healthy leaf → model should predict "Healthy" with evidence description ("no lesion regions detected above threshold"), not force a disease label.
- **Edge case**: Uploads an ambiguous/low-confidence image (e.g., blurry, wrong crop, non-leaf object) → system should flag low confidence and avoid a confident wrong diagnosis with a fabricated explanation.
- **Anti-use-case**: System must not present a confident diagnosis without also surfacing confidence and the differential reasoning — a bare label with no evidence defeats the entire point of the project.

### Persona: Developer / judge (test-suite persona)
- **Primary**: Runs the PlantDoc held-out set through the Attention Auditor, gets a weakness_profile.json ranking failure patterns by cause and priority.
- **Edge case**: A misprediction where Grad-CAM overlap with ground-truth lesion is high but the prediction is still wrong (genuinely hard visual case — two diseases that look alike) vs low overlap (shortcut).
- **Anti-use-case**: The Attention Auditor must not be used to silently "fix" the demo by cherry-picking only high-overlap correct examples — the report should show real failure cases, since that is the credibility differentiator described in Section 2.

## 5. Proposed Solution

### 5.1 High-Level Design

```
                         ┌─────────────────────────────┐
                         │        Data Pipeline         │
                         │  PlantVillage + New Plant     │
                         │  Diseases Dataset (augmented) │
                         │  + MultiplePlantDiseases      │
                         │  = ~100k-110k training images │
                         │  PlantDoc = held-out field    │
                         │  test set (never trained on)  │
                         └──────────────┬────────────────┘
                                        │
                                        ▼
                         ┌─────────────────────────────┐
                         │      Prediction Engine        │
                         │  MobileNetV2 (transfer learn) │
                         │  224×224, batch 32-64, AMP    │
                         │  Output: top-K classes + conf │
                         └──────────────┬────────────────┘
                                        │
                       ┌────────────────┴────────────────┐
                       ▼                                   ▼
         ┌───────────────────────────┐        ┌───────────────────────────┐
         │   INFERENCE PATH (live)    │        │   TEST PATH (offline)      │
         │   single image, farmer     │        │   batch, PlantDoc set,     │
         │   facing                   │        │   developer facing         │
         └──────────────┬──────────────┘        └──────────────┬──────────────┘
                        ▼                                       ▼
         ┌───────────────────────────┐        ┌───────────────────────────┐
         │  Visual Evidence Extractor │        │  Visual Evidence Extractor │
         │  (Grad-CAM++, same hook)   │        │  (same as left, batched)   │
         └──────────────┬──────────────┘        └──────────────┬──────────────┘
                        ▼                                       ▼
         ┌───────────────────────────┐        ┌───────────────────────────┐
         │   Symptom Translator       │        │   Attention Auditor        │
         │   (rule-based: color +     │        │   Heatmap vs ground-truth  │
         │   contour shape → vocab)   │        │   bbox IoU/centroid score  │
         └──────────────┬──────────────┘        └──────────────┬──────────────┘
                        ▼                                       ▼
         ┌───────────────────────────┐        ┌───────────────────────────┐
         │  Differential Reasoner     │        │   Mistake Detector          │
         │  (compares top-K classes,  │        │   pred != true label        │
         │  explains what ruled       │        │   + overlap score joins     │
         │  runner-ups out)           │        │   to classify cause          │
         └──────────────┬──────────────┘        └──────────────┬──────────────┘
                        ▼                                       ▼
         ┌───────────────────────────┐        ┌───────────────────────────┐
         │  Explanation JSON +        │        │   Pattern Clusterer         │
         │  Treatment Lookup          │        │   (disease-pair, crop,       │
         │                            │        │   overlap band, bg type)     │
         └──────────────┬──────────────┘        └──────────────┬──────────────┘
                        ▼                                       ▼
         ┌───────────────────────────┐        ┌───────────────────────────┐
         │  Web UI: image + heatmap   │        │   weakness_profile.json     │
         │  overlay + "why?" toggle   │        │   (ranked, cause-labeled)   │
         └────────────────────────────┘        └──────────────┬──────────────┘
                                                                 ▼
                                                  ┌───────────────────────────┐
                                                  │  Fix Loop (manual/future)  │
                                                  │  shortcut → add field data │
                                                  │  undertrained → oversample │
                                                  │  hard → note as limitation │
                                                  └───────────────────────────┘
```

Both paths share the same trained model and the same Grad-CAM hook — this is intentional: the farmer-facing explanation and the developer-facing audit are two consumers of one evidence-extraction mechanism, not two separate systems.

### 5.2 Detailed Design

#### 5.2.1 Data Pipeline
- **Training corpus**: New Plant Diseases Dataset ([Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset), pre-augmented PlantVillage, ~87k images) + MultiplePlantDiseases ([Kaggle](https://www.kaggle.com/datasets/samareshkumar/multipleplantdiseases), multi-crop) merged with a unified class label schema, target 100k-110k images.
- **Held-out field test set**: PlantDoc ([GitHub](https://github.com/pratikkayal/PlantDoc-Dataset), 2,598 images, 13 species, up to 17-28 disease classes depending on split, with bounding-box annotations) — never included in training, used only for the Attention Auditor and reported field-accuracy metric.
- **Optional live-demo set**: 50-100 self-photographed leaf images for the in-person IIT Madras demo/backup.
- **Class schema**: unify label naming across source datasets (e.g. "Tomato___Early_blight" vs "Early Blight") into one canonical `disease_id` taxonomy before merging. This mapping is a one-time script, output as `class_map.json`.
- **Split**: train/val split from the merged lab corpus (e.g. 85/15); PlantDoc kept entirely separate as test-only.

#### 5.2.2 Prediction Engine
- Architecture: MobileNetV2, ImageNet-pretrained backbone, fine-tuned classification head for the unified disease taxonomy.
- Input: 224×224 RGB.
- Training: batch size 32-64, mixed precision (`torch.cuda.amp`), fits RTX 3050 4GB with headroom (see cost analysis).
- Output: softmax over all disease classes, top-K (K=3 recommended) retained for the Differential Reasoner.

#### 5.2.3 Visual Evidence Extractor (Grad-CAM++)
- Hooks registered on the last convolutional block of the trained MobileNetV2.
- Forward pass + partial backward pass w.r.t. the predicted class produce a class-activation heatmap.
- Heatmap thresholded (e.g. top 20% activation) to produce discrete "hot regions" with bounding coordinates — this discretized region is the shared input to both the Symptom Translator (inference path) and the Attention Auditor (test path).

#### 5.2.4 Symptom Translator (inference path only)
- Rule-based, not learned. Within each hot region, compute:
  - Location relative to leaf (margin / interveinal / lower surface) via simple leaf-segmentation heuristics.
  - Color signature via HSV clustering (brown-black / yellow halo / water-soaked).
  - Lesion shape via contour stats (circularity, eccentricity) → concentric-ring vs irregular vs angular.
- Maps the (location, color, shape) tuple to a small per-disease vocabulary lookup table, built during dataset study (Week 1 task).

#### 5.2.5 Differential Reasoner (inference path only)
- Takes top-K predicted classes.
- If confidence gap between rank 1 and rank 2 is small (below a set threshold, e.g. 15 percentage points): generate a sentence naming what visual feature separated them (e.g. ring pattern present → Early Blight over Late Blight).
- If gap is large: state which features ruled out the next class.
- This reasoning is table-driven from a small disease-confusion-pair reference (built alongside the Symptom Translator vocabulary), not generated by a second model.

#### 5.2.6 Attention Auditor (test path only)
- For each PlantDoc test image: compute IoU (or centroid-distance fallback if bbox shape is irregular) between the Grad-CAM hot-region mask and the PlantDoc ground-truth lesion bounding box.
- Output per-image: `overlap_score`, `predicted_class`, `true_class`, `correct` (bool).
- This is the component with no direct analog in the current Reaper KDM and is the main new engineering piece (Section 6, Q1).

#### 5.2.7 Mistake Detector + Pattern Clusterer + Weakness Profiler (test path only — direct structural analog to Reaper KDM)
- **Mistake Detector**: flags `predicted_class != true_class`.
- **Cause classification** (this project's analog to Reaper's undertrained/fundamentally-weak split):
  - `shortcut_learning`: wrong prediction AND `overlap_score` below threshold (model looked at the wrong region).
  - `genuinely_hard`: wrong prediction AND `overlap_score` above threshold (model looked at the right region, still confused two visually similar diseases).
  - `undertrained`: cross-referenced against training corpus — disease class had low representation in the merged training set.
- **Pattern Clusterer**: groups mistakes by disease-pair confused, crop type, overlap-score band, and background complexity (PlantVillage-style vs PlantDoc-style).
- **Weakness Profiler**: emits ranked `weakness_profile.json`, structurally identical in spirit to Reaper's:
```json
{
  "pattern_id": "tomato_earlyblight_lateblight_confusion",
  "frequency": 0.14,
  "cause": "shortcut_learning",
  "avg_overlap_score": 0.22,
  "example_images": ["plantdoc_0231.jpg", "plantdoc_0447.jpg"],
  "priority": 0.81
}
```

#### 5.2.8 Fix Loop (manual for competition; automatable later)
- `shortcut_learning` → add more field-condition images for that disease pair (do not just add more lab images — this is the key lesson from the Root Cause Analyzer's classification).
- `undertrained` → oversample that pattern in the training corpus, retrain.
- `genuinely_hard` → documented as an honest model limitation in the report, not silently hidden.

#### 5.2.9 Treatment Lookup
- Simple structured JSON keyed by `disease_id` → `{treatment, cultural_practice, notes}`. Not a second model — a curated reference table, explicitly presented as such.

#### 5.2.10 Web UI
- Upload page → prediction + confidence displayed immediately.
- Heatmap overlay rendered on the original image.
- "Why did the model say this?" toggle reveals the Explanation JSON as plain-language text (Symptom Translator + Differential Reasoner output).
- Treatment section shown below.
- Fallback mode: if live inference fails (network/hardware issue during the finals), precomputed results for 2-3 demo images can be shown instead.

### 5.3 Sequence Diagram — Live Inference (Farmer Path)

```
User → WebUI: upload leaf photo
WebUI → PredictionEngine: image
PredictionEngine → WebUI: top-K classes + confidence
WebUI → VisualEvidenceExtractor: request Grad-CAM for top-1 class
VisualEvidenceExtractor → WebUI: heatmap + hot regions
WebUI → SymptomTranslator: hot regions
SymptomTranslator → WebUI: visual_signature text
WebUI → DifferentialReasoner: top-K classes + confidences
DifferentialReasoner → WebUI: differential text
WebUI → TreatmentLookup: disease_id
TreatmentLookup → WebUI: treatment text
WebUI → User: prediction + heatmap overlay + explanation + treatment
```

### 5.4 Sequence Diagram — Offline Test Suite (Developer Path)

```
Dev → TestRunner: run(PlantDoc test set)
loop for each test image
  TestRunner → PredictionEngine: image
  PredictionEngine → TestRunner: predicted_class
  TestRunner → VisualEvidenceExtractor: image, predicted_class
  VisualEvidenceExtractor → TestRunner: heatmap
  TestRunner → AttentionAuditor: heatmap, ground_truth_bbox
  AttentionAuditor → TestRunner: overlap_score
  TestRunner → MistakeDetector: predicted_class, true_class, overlap_score
  MistakeDetector → TestRunner: is_mistake, cause
end
TestRunner → PatternClusterer: all mistake records
PatternClusterer → TestRunner: ranked pattern list
TestRunner → WeaknessProfiler: ranked pattern list
WeaknessProfiler → Dev: weakness_profile.json
```

## 6. Alternatives Considered

| Alternative | Pros | Cons | Why Rejected |
|---|---|---|---|
| Second neural net as "explainer" (e.g. a captioning model trained to describe heatmaps) | Potentially richer, more natural-sounding explanations | Itself a black box; adds training complexity, data requirement, and VRAM/time cost the 4-week timeline can't absorb; undermines the "no black box" pitch by hiding reasoning in another opaque model | Rule-based translator is transparent, fast to build, and judges can inspect the exact rule that fired |
| ResNet50 or larger backbone | Slightly higher ceiling accuracy | ~3.5-4.5GB VRAM, likely OOMs or forces batch size 1 on the RTX 3050 4GB; marginal accuracy gain not worth the training friction | MobileNetV2 fits comfortably, trains faster, and doubles as a "field-deployable, low-power" story point |
| Train and validate only on PlantVillage (no PlantDoc held-out set) | Simpler, single dataset, less pipeline complexity | Reported accuracy would be inflated/uninformative due to PlantVillage's clean-background shortcut problem (Section 2); no way to demonstrate the Attention Auditor's core value proposition | Field-condition held-out testing is the credibility differentiator for this project; without it the EDM has no failure cases to analyze |
| Fully automated closed-loop retraining during the competition window | Would fully mirror Reaper's KDM training-emphasis loop | Requires multiple training generations, more compute time and calendar time than 4 weeks allows; risk of not finishing a working demo in time | One manual audit pass + documented fix loop as future work delivers the analytical result without the retraining time cost |

## 7. Implementation Plan

### Milestones

| Milestone | Description | Est. Effort | Owner |
|---|---|---|---|
| M1: Data pipeline | Merge Kaggle datasets, build `class_map.json`, verify PlantDoc held-out separately | 3-4 days | Gautham |
| M2: Baseline classifier | Train MobileNetV2, hit ~95% val accuracy on lab split | 3-4 days | Gautham |
| M3: Grad-CAM integration | Hook last conv layer, verify heatmaps visually align with lesions on known-correct predictions | 2-3 days | Gautham |
| M4: Symptom Translator + Differential Reasoner | Build vocabulary lookup table, confusion-pair reference, wire into explanation JSON | 3-4 days | Gautham |
| M5: Attention Auditor + KDM-style test suite | IoU/overlap scoring against PlantDoc bboxes, Mistake Detector, Pattern Clusterer, weakness_profile.json | 3-4 days | Gautham |
| M6: Treatment lookup + Web UI | Build upload page, heatmap overlay, explanation toggle, treatment section | 4-5 days | Gautham |
| M7: Report + demo polish | Write up field-vs-lab accuracy comparison, shortcut-vs-hard breakdown, prep live + fallback demo | 2-3 days | Gautham |

Total: ~4 weeks, matching the Aug 13 registration deadline runway.

### Rollout Strategy
- No staged rollout needed (single-developer, competition demo context, not a production service).
- Fallback plan for the live demo: precomputed explanation JSON + heatmap for 2-3 known images, swapped in if live inference or network fails at IIT Madras.

## 8. Testing Strategy

- **Unit tests**: class_map.json label mapping correctness; Grad-CAM hook produces non-empty activation for a known image; treatment lookup returns expected entry for each disease_id.
- **Integration tests**: full inference path (image in → explanation JSON out) on a small fixed set of known images with expected top-1 class.
- **Edge case tests** (from Section 4): healthy leaf input, low-confidence/ambiguous input, non-leaf image input — verify system does not fabricate a confident diagnosis without appropriate confidence flagging.
- **The Attention Auditor test suite itself IS the primary "model quality" test** — run against the full PlantDoc set, report field accuracy, overlap-score distribution, and cause breakdown (`shortcut_learning` / `undertrained` / `genuinely_hard` percentages) in the final report.

## 9. Monitoring & Observability

Not applicable in the production-service sense (no deployed backend with live users). For the demo/report context, the equivalent is:
- Track val accuracy, field (PlantDoc) accuracy, and per-class confusion matrix as the core metrics.
- Track `overlap_score` distribution across the PlantDoc test set as the core "is the model reasoning correctly" metric — this is the number that differentiates this project from a bare classifier.

## 10. Security & Privacy

- No user accounts, no persistent storage of uploaded farmer images required for the demo scope — process in-memory, discard after response, and state this explicitly if asked by judges.
- No PII involved (leaf photos only).

## 11. Cost Analysis

- **Engineering effort**: ~4 weeks solo, per Section 7 milestones.
- **Compute**: local RTX 3050 4GB laptop, no cloud training cost required. MobileNetV2 fine-tuning on ~100k images completes in a few hours per run.
- **VRAM budget** (established in prior discussion): MobileNetV2 batch 32-64 at 224×224 ≈ 1.5-3GB training; Grad-CAM inference adds ≈200-500MB on top of a ~sub-1GB single-image inference footprint — comfortably within the 4GB card.
- **No external API costs** (no cloud inference dependency for the core demo).

## 12. Stretch Goals (Out of Core Scope, Post-M6)

These are explicitly **not** part of the core M1-M7 deliverable (Section 7). They are documented here so the boundary between "built" and "roadmap" is clear and defensible in front of judges, rather than blurred.

### 12.1 Deployment & Access Tiers (non-technical, addresses "how does this reach farmers" Q&A)
The core web app is one access point among several realistic delivery layers for rural Tamil Nadu, in decreasing order of connectivity assumed:
1. **Direct web app** (core deliverable) — farmer or intermediary uploads photo via browser, full EDM output.
2. **MMS/SMS gateway** (stretch) — farmer with a basic camera phone sends an MMS photo to a registered number (e.g. via Twilio's MMS API); backend runs prediction + EDM, replies via SMS with disease name and a short plain-language Symptom Translator summary (heatmap not deliverable over SMS). No app or smartphone required.
3. **Common Service Centre / extension officer relay** (stretch, no engineering required) — existing Tamil Nadu CSC kiosk network or Krishi Vigyan Kendra extension officers use the web app on the farmer's behalf; addresses farmers with no phone at all. This tier requires no new build — it's a usage-model note for the report, not a feature.

Scoping note for Q&A: the project explicitly solves the diagnostic accuracy and explainability problem, not last-mile rural connectivity — connectivity access already has existing government/cooperative infrastructure that predates and is independent of this project.

### 12.2 On-Device / Offline Mobile Inference
- **Approach**: PyTorch model → ONNX → TensorFlow.js (browser-based, avoids a separate React Native build) with INT8 post-training quantization, cached via a service worker for offline use in the existing web app.
- **React Native explicitly out of scope** — same web codebase reused instead of a separate native app; avoids app-store install friction that intermediaries (CSC operators, extension officers) would be unlikely to adopt anyway.
- **Known limitation, disclose directly if asked**: Grad-CAM (backward-pass gradient computation) does not run in TFLite/quantized inference runtimes, which are deliberately forward-pass-only and often operator-fused for speed. Offline on-device mode therefore yields **prediction + confidence only** (no heatmap, no Symptom Translator, no Differential Reasoner) until connectivity returns and the full EDM can run server-side. This is a deliberate, disclosed scope boundary, not an oversight.
- **Deliverable if time allows in week 4**: a working TF.js export demonstrated offline, with reported model size and on-device inference latency — not a full production app.

### 12.3 Pest Detection
- Pest damage (chewed margins, holes, webbing, sap-sucking discoloration) is visually distinct from fungal/bacterial lesion patterns and is a genuine scope expansion, not a small add-on.
- PlantDoc already includes some pest-damage-adjacent classes within its 28 categories — partial coverage may already exist.

**Data sources for pest detection (found and evaluated):**

| Dataset | Content | Size | Why it fits |
|---|---|---|---|
| [Crop Pest and Disease Dataset (Kaggle)](https://www.kaggle.com/datasets/irakozekelly/crop-pest-and-disease-dataset) | Pest **and** disease images together, across Cashew, Cassava, Maize, Tomato, 22 classes, expert-validated by plant virologists, CC BY 4.0 licensed | 24,881 raw images, 102,976 pre-augmented images | **Best primary fit** — it's already framed as crop-leaf pest/disease damage (not bare insect photos), already augmented past 100k, and directly extends the existing taxonomy pattern used for the disease classifier |
| [Agricultural Pests Image Dataset (Kaggle)](https://www.kaggle.com/datasets/vencerlanz09/agricultural-pests-image-dataset) | Common agricultural pest images by insect type | Moderate size | Secondary/supplementary — useful for widening pest-species coverage beyond the 4 crops above |
| [IP102 (GitHub, CVPR 2019 benchmark)](https://github.com/xpwu95/IP102) | 102 insect pest categories, hierarchical taxonomy tied to 8 crop groups (Rice, Corn, Wheat, Beet, Alfalfa, Vitis, Citrus, Mango), ~19k images with bounding boxes | 75,000+ images | Academic-standard reference set; framed around identifying the insect itself rather than leaf damage, so would need relabeling/filtering toward a "damage on leaf" framing to stay consistent with the disease taxonomy — treat as a supplementary source, not primary |

- **Revised recommendation given these sources**: the Crop Pest and Disease Dataset is a strong enough fit (pre-augmented, expert-validated, already leaf-damage-framed) that folding pest classes in is more tractable than originally scoped — worth a Week 3 checkpoint to decide whether to promote pest detection from "2-3 bonus classes" to a fuller secondary taxonomy (e.g. covering tomato and corn pest damage, since those crops overlap with the existing disease classes and let the report show a direct pest-vs-disease differential on the same crop).
- **Deliverable if time allows in week 3-4**: fold pest classes for at least the crops shared with the disease taxonomy (tomato, corn) as a limited but coherent proof of concept, using the Crop Pest and Disease Dataset as the primary source. Full pest coverage across all crops and/or a two-stage disease/pest triage architecture remains documented as future work only.

## 13. Open Questions — Resolved

| ID | Question | Priority | Owner | Resolution |
|---|---|---|---|---|
| Q1 | Exact overlap-score metric: IoU against PlantDoc bbox, or centroid-distance, or both combined? | important | Gautham | **Resolved — use both, IoU as primary, Pointing Game (centroid-in-box) as secondary.** See 13.1 for reasoning. |
| Q2 | Symptom vocabulary + confusion-pair reference table: which disease classes get priority given 4-week limit? | important | Gautham | **Resolved — prioritize by dataset-class-count overlap AND relevance to crops grown in Tamil Nadu.** See 13.2 for reasoning and final priority order. |
| Q3 | Live demo hardware at IIT Madras | nice-to-know | Gautham | **Resolved — same HP Victus laptop used throughout development.** No separate demo-hardware track needed; keeps dev/test/demo environment identical, removing a variable from pre-finals troubleshooting. |
| Q4 | Whether "genuinely hard" cases should get a model-side fix attempt in the 4-week window | nice-to-know | Gautham | **Resolved — leave as documented limitation, no fix attempted.** Consistent with the project's own framing (Section 5.2.8): genuinely-hard cases are an honest finding to report, not a defect to hide or rush-fix at the cost of the core deliverable. |
| Q5 | Whether to pursue automated fix-loop retraining as a stretch goal | nice-to-know | Gautham | **Resolved — yes, pursue as stretch goal, with overfitting/underfitting checks added as a required part of that loop.** See 13.3 for what this adds to the fix loop. |

### 13.1 Q1 Reasoning — Metric Choice for the Attention Auditor

**Decision: report both IoU and Pointing Game accuracy, with IoU as the primary reported number and Pointing Game as a secondary robustness check.**

Points in favor of this combination, not just one metric alone:

- **IoU is the field-standard metric.** The original Grad-CAM paper itself evaluates localization quality using IoU (reporting 49.6 IoU on PASCAL VOC 2012 versus 44.6 for plain CAM), and it remains one of the most commonly used metrics for CAM-family localization evaluation in the wider literature. Reporting IoU means your numbers are directly comparable to how other Grad-CAM work is evaluated — useful if a judge with an ML background asks how you validated it.
- **But IoU can unfairly punish irregular targets.** IoU assumes reasonably box-shaped, compact objects (its precedent is PASCAL VOC-style rigid object detection). Disease lesions are often diffuse, irregular blobs rather than tight rectangles, so a heatmap that is genuinely centered on the correct symptom can still score a mediocre IoU purely because the lesion shape doesn't fill a bounding box well — this would misclassify some cases as `shortcut_learning` when they're actually fine.
- **Pointing Game is more tolerant of exactly this case.** It only checks whether the point of maximum heatmap activation falls inside the ground-truth region (a hit/miss test), which is a standard weakly-supervised-localization metric specifically used because it's robust to imprecise or irregular box shapes. This makes it a good sanity check against IoU's stricter penalty.
- **Using both gives you a diagnostic signal, not just a score.** A case with low IoU but a Pointing Game hit is informative on its own — it tells you the model's peak attention is roughly right but its overall "focus area" is diffuse or oversized, which is a different and more forgivable failure than a case that misses on both metrics (a stronger shortcut-learning signal). This nuance is exactly the kind of detail that makes the Attention Auditor's cause classification more defensible under judge questioning.

Practical implementation note: compute both per PlantDoc test image, store both scores in the weakness_profile.json records, and use IoU as the primary threshold for the `shortcut_learning` vs `genuinely_hard` split, with Pointing Game as a tie-breaker/cross-check when IoU sits near the threshold boundary.

### 13.2 Q2 Reasoning — Disease Class Priority for the Symptom Translator & Confusion-Pair Table

**Decision: priority is set by the intersection of (a) how well a crop's disease classes are represented across the chosen datasets, and (b) how relevant that crop actually is to Tamil Nadu agriculture** — not dataset representation alone, since a project motivated by helping Tamil Nadu farmers (Section 2.1) should prioritize the crops those farmers actually grow.

**What Tamil Nadu actually grows** (per TNAU/ICAR and state agricultural profiles): rice/paddy, groundnut, cotton, sugarcane, millets, pulses (black gram, green gram), coconut, banana, mango, and — in the horticulture/vegetable segment specifically (Thanjavur, Dindigul, and similar districts) — tomato, brinjal (eggplant), okra, onion, and chilli. Cashew is also a notable Tamil Nadu crop (Panruti Cashew has a GI tag).

**What the chosen datasets actually cover well**: PlantVillage / New Plant Diseases Dataset / PlantDoc / MultiplePlantDiseases are largely built around globally common temperate and horticultural crops — tomato, potato, corn/maize, apple, grape, peach, bell pepper, strawberry, cherry, citrus, soybean, squash — which skews toward US/global agricultural research conventions, not Tamil Nadu's actual cropping profile.

**Where the two actually overlap** (this is the honest finding, worth stating directly in the report rather than glossing over):

| Crop | Dataset coverage | Tamil Nadu relevance | Priority |
|---|---|---|---|
| **Tomato** | Strong (PlantVillage, New Plant Diseases, PlantDoc, MultiplePlantDiseases all include it) | Strong — grown widely (Thanjavur, Dindigul, and other horticulture districts) | **1st — highest overlap on both axes** |
| **Corn / Maize** | Strong (present across all four datasets) | Moderate — grown as a secondary crop, notably in rice-fallow rotation | **2nd** |
| **Pepper / Capsicum (bell pepper in datasets)** | Moderate (PlantVillage, PlantDoc) | Moderate — chilli is a real Tamil Nadu cash crop; bell pepper and chilli are the same genus, and general lesion/disease patterns often transfer reasonably, though not identically | **3rd**, with the caveat about genus-level transfer noted honestly in the report, not overstated |
| **Potato** | Strong in datasets | Weak — only a minor Tamil Nadu crop, mostly in the Nilgiris hill districts | **4th — deprioritized despite strong dataset coverage**, precisely because TN relevance is the deciding factor here, not just data availability |
| Rice, groundnut, cotton, sugarcane, coconut, banana, mango | Weak to absent in the chosen datasets | Strong — these are TN's actual leading crops | **Not covered in core scope** — an honest, disclosed gap (see below) |

**A useful cross-tie for the pest detection stretch goal (Section 12.3)**: the Crop Pest and Disease Dataset already includes **Cashew** alongside Maize and Tomato — and cashew is a genuine, GI-tagged Tamil Nadu crop (Panruti). This makes the pest-detection stretch goal a stronger fit for the "actually relevant to Tamil Nadu" framing than the core disease classifier currently is, and is worth highlighting in the report as a partial mitigation of the gap above.

**Disclosure recommendation for the report/Q&A**: state plainly that the core classifier's crop coverage is dataset-driven rather than a full match to Tamil Nadu's cropping profile, and that Tomato → Corn → Pepper is the deliberate priority order chosen specifically to maximize real-world relevance within that constraint, with rice/groundnut/cotton/sugarcane/coconut named as a clear, honest scope gap and candidate for future work. This is the same "know your system's boundary" posture that held up well for the connectivity Q&A (Section 12.1).

### 13.3 Q5 Addendum — Overfitting/Underfitting Checks in the Automated Fix Loop

Since the automated fix-loop retraining is being pursued as a stretch goal, each retraining pass triggered by the Weakness Profiler must include, not just an oversampled batch and a new accuracy number:

- **Train/val loss curve check per retraining pass** — a widening gap between train and val loss after oversampling a weakness pattern is a direct overfitting signal, especially likely here since oversampling by design repeats a small set of images more heavily.
- **Held-out PlantDoc field accuracy re-check after every retraining pass, not just lab val accuracy** — this is the more important check specific to this project: it's possible to raise lab-split accuracy on the oversampled pattern while *not* improving (or even regressing) field accuracy, if the retraining pass reinforces lab-specific visual cues rather than the actual symptom. This directly reuses the Attention Auditor's overlap-score check (13.1) as a post-retraining regression test, not just a one-time audit.
- **Underfitting check**: if a retraining pass shows both train and val loss failing to improve on the oversampled pattern, that's a signal the `undertrained` cause classification was wrong and the pattern may actually be `genuinely_hard` — feed this back into the Weakness Profiler's cause label rather than treating the retraining as simply "not done long enough."
- Track these three checks per generation in the same spirit as the weakness_profile.json's `avg_cp_loss` tracking in Reaper's KDM — i.e., a running log of train/val loss gap, PlantDoc accuracy, and per-pattern cause-label stability across retraining generations, so the fix loop's own effectiveness is measurable, not assumed.

## 14. References

**Motivation / problem statement sources:**
- FAO-cited global loss figures (pest and disease losses): https://www.thinkglobalhealth.org/article/india-climate-change-drives-pesticide-use-harming-farmers-health
- Indian crop loss estimate (~30%, ~₹90,000 crore/year): https://kshema.co/common-crop-diseases-and-how-to-prevent-them/
- North Indian farmer pesticide use/misuse survey (label reading, banned-pesticide awareness): https://pmc.ncbi.nlm.nih.gov/articles/PMC9810978/
- Manual disease identification challenges at scale, smartphone-based diagnosis framing: https://www.biorxiv.org/content/10.1101/702621.full.pdf
- India agriculture dependency and diagnostic-scale challenges: https://arxiv.org/pdf/2011.04056
- Early detection lowering pesticide expense (2025 review, PMC): https://pmc.ncbi.nlm.nih.gov/articles/PMC12565507/
- Imaging-based early detection enabling targeted vs. blanket pesticide use (*Plant Disease* journal): https://apsjournals.apsnet.org/doi/10.1094/PDIS-03-15-0340-FE
- Early detection/action limiting large-scale pesticide need (CABI Agriculture and Bioscience research agenda, 65 contributing scientists): https://cabiagbio.biomedcentral.com/articles/10.1186/s43170-024-00273-8


- PlantVillage dataset (Kaggle): https://www.kaggle.com/datasets/emmarex/plantdisease
- New Plant Diseases Dataset (Kaggle, augmented): https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset
- MultiplePlantDiseases (Kaggle): https://www.kaggle.com/datasets/samareshkumar/multipleplantdiseases
- PlantDoc dataset (field-condition, bbox-annotated): https://github.com/pratikkayal/PlantDoc-Dataset

**Pest detection sources (Section 12.3):**
- Crop Pest and Disease Dataset (Kaggle, primary pest source): https://www.kaggle.com/datasets/irakozekelly/crop-pest-and-disease-dataset
- Agricultural Pests Image Dataset (Kaggle, supplementary): https://www.kaggle.com/datasets/vencerlanz09/agricultural-pests-image-dataset
- IP102 Insect Pest Recognition benchmark (GitHub, academic reference): https://github.com/xpwu95/IP102

**Attention Auditor metric sources (Section 13.1):**
- Grad-CAM original paper (IoU on PASCAL VOC 2012): https://www.academia.edu/120473338/Grad_CAM_Visual_Explanations_from_Deep_Networks_via_Gradient_Based_Localization
- Grad-CAM/CAM localization evaluation metrics overview (IoU, Dice, Pointing Game): https://www.emergentmind.com/topics/gradient-weighted-class-activation-mapping-grad-cam
- Pointing Game metric usage example: https://arxiv.org/pdf/2207.01769

**Tamil Nadu crop profile sources (Section 13.2):**
- District-wise Tamil Nadu crop production: https://www.agrifarming.in/district-wise-crop-production-in-tamil-nadu
- Tamil Nadu major crops (rice, cotton, groundnut, sugarcane, etc.): https://tamilnadu.pscnotes.com/geography-tamil-nadu/major-crops-of-tamil-nadu-2/
- ICAR Tamil Nadu agricultural profile: https://icar.org.in/en/node/17291
- TNAU horticulture/food crop profile (Panruti Cashew GI tag, etc.): https://sugarcane.res.in/wp-content/uploads/2026/02/Agricultural-Briefs-of-Tamil-Nadu.pdf
- Reaper chess engine KDM design (internal reference, Section 11 of Reaper improvement plan) — structural template for this spec's Attention Auditor / Mistake Detector / Pattern Clusterer / Weakness Profiler pipeline.
