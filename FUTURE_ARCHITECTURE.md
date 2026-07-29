# Future Architecture: Hierarchical Crop and Disease Classification

## 1. Objective

Change the current flat disease classifier into a hierarchical predictor that returns:

```text
Image
  ↓
Shared visual backbone
  ├── Crop head     → Tomato (99%)
  └── Disease head  → Early Blight (98%)
```

The system will use one neural network, one shared image representation, and one
training run. It will not require a separately trained crop classifier.

## 2. Current project and dataset findings

The current implementation uses a MobileNetV2 backbone with one 87-class disease
classification head. Training is implemented in `model/train.py`, and inference is
implemented in `app/inference.py`.

The merged dataset currently contains:

- 87 disease/health classes
- 156,033 images
- 24 crop groups
- 11 tomato classes
- 49,201 tomato images

Examples of existing class folders are:

```text
tomato_early_blight
tomato_late_blight
tomato_healthy
potato_early_blight
apple_scab
```

Therefore, the crop label is already encoded in every disease label. Crop labels can
be generated deterministically from the canonical class names, without collecting a
new dataset. The disease label remains the existing 87-class target.

## 3. Proposed model

The model will retain a single MobileNetV2 feature extractor and replace the single
classifier with two heads:

```text
Input image
    ↓
MobileNetV2 shared backbone
    ↓
Global feature vector
    ├── crop_head: Linear(features, number_of_crops)
    ├── disease_head: Linear(features, number_of_diseases)
    └── symptom_head: Linear(features, number_of_symptoms)
```

The heads will output raw logits. Softmax will be applied only during evaluation and
inference, matching the current project convention.

Suggested model interface:

```python
outputs = model(images)

outputs["crop_logits"]       # [batch, number_of_crops]
outputs["disease_logits"]    # [batch, 87]
outputs["symptom_logits"]    # [batch, number_of_symptoms]
```

The disease head may initially remain global across all crops. A later version can
add crop-conditioned masking or crop-specific disease heads if validation shows that
this improves accuracy.

The symptom head is multi-label rather than mutually exclusive. An image may contain
several symptoms at once, such as lesions, yellow halos, curling, and powdery growth.
It should use independent sigmoid outputs and a weighted `BCEWithLogitsLoss`. Example
symptoms include `lesions_present`, `yellow_halo`, `leaf_curling`, `rust_pustules`,
`powdery_growth`, `necrosis`, `concentric_rings`, and `water_soaked_lesions`.
The symptom head is auxiliary evidence and does not replace disease classification.

## 4. Label generation

Each ImageFolder class will produce two targets:

```text
disease_id: tomato_early_blight
    crop_id:    tomato
```

The multi-task dataset will additionally provide a multi-label symptom vector. Disease
folders alone cannot reliably provide symptom labels; they must come from expert
annotation, a reviewed knowledge base, or audited weak labeling. Images without
trustworthy symptom labels must use a symptom-loss mask, not fabricated negative labels.

The crop vocabulary must be generated from the canonical class map rather than by
naively splitting every string at the first underscore. This is important for names
such as `bottle_gourd_anthracnose`, `bell_pepper`, and `tomato_spider_mites`.

Recommended metadata files:

```text
model/checkpoints/idx_to_disease.json
model/checkpoints/idx_to_crop.json
model/checkpoints/disease_to_crop.json
```

`disease_to_crop.json` will be saved with the checkpoint so inference does not depend
on reconstructing labels from folder names.

## 5. Training objective

The training dataset will return:

```python
image, disease_index, crop_index
```

The two classification losses will be combined:

```python
disease_loss = CrossEntropyLoss()(disease_logits, disease_targets)
crop_loss = CrossEntropyLoss()(crop_logits, crop_targets)
symptom_loss = BCEWithLogitsLoss(pos_weight=symptom_pos_weight)(symptom_logits, symptom_targets)
loss = disease_loss_weight * disease_loss + crop_loss_weight * crop_loss + symptom_loss_weight * symptom_loss
```

Recommended initial configuration:

```yaml
model:
  crop_loss_weight: 0.35
  disease_loss_weight: 1.0
  symptom_loss_weight: 0.25
```

The crop task is easier and has fewer classes, so its loss should not dominate the
disease task. These weights should be configurable and tuned using validation data.

The existing augmentation pipeline can be retained initially. The train/validation
split must preserve class and crop representation; a stratified split is preferred
for future training because the dataset is imbalanced across crops and diseases.

Run an ablation with symptom loss disabled to verify that symptom supervision improves
disease macro-F1 rather than merely changing the representation.

## 6. Inference flow

The existing LeafGate will continue to run first:

```text
Uploaded image
    ↓
LeafGate
    ├── rejected → non_leaf_input
    └── accepted
          ↓
      shared model forward pass
          ↓
      crop probabilities + disease probabilities + symptom probabilities
```

The response will be extended with hierarchical information while preserving the
current disease fields for frontend compatibility:

```json
{
  "crop_prediction": {
    "label": "tomato",
    "display_name": "Tomato",
    "confidence": 0.99
  },
  "disease_prediction": {
    "label": "tomato_early_blight",
    "display_name": "Early Blight",
    "confidence": 0.98
  },
  "symptoms": [
    {"label": "lesions_present", "present": true, "confidence": 0.94},
    {"label": "yellow_halo", "present": true, "confidence": 0.81}
  ],
  "hierarchy": [
    {"stage": "crop", "label": "Tomato", "confidence": 0.99},
    {"stage": "disease", "label": "Early Blight", "confidence": 0.98}
  ]
}
```

The current `top_k_classes` and `top_k_confidences` fields should remain available
so existing explanations, differential reasoning, and fallback demos continue to
work.

Symptoms are evidence, not independently confirmed diagnoses. Calibrate symptom
confidence separately, and allow unknown/insufficient-image outcomes when symptoms
are not visible.

## 7. Crop-conditioned disease confidence

There are two possible inference policies.

### Initial policy: independent heads

Use the crop head and disease head directly. This is simplest, preserves the existing
87-class disease taxonomy, and provides a clear baseline.

### Recommended follow-up: consistency-aware probabilities

Use the learned crop prediction to constrain disease probabilities. For a predicted
crop, disease candidates belonging to other crops can be down-weighted or masked.
The final joint score can be represented as:

```text
P(crop, disease | image)
≈ P(crop | image) × P(disease | image, crop)
```

This should only be enabled after measuring whether it improves validation accuracy.
It can amplify an incorrect crop prediction if applied too aggressively, so the
system should retain an uncertainty path when crop confidence is low.

## 8. Checkpoint and compatibility plan

The new architecture will not be fully compatible with the current single-head
checkpoint because the model output dimensions and classifier parameters change.

Migration plan:

1. Keep the current checkpoint unchanged as a rollback and comparison baseline.
2. Reuse the pretrained MobileNetV2 backbone weights.
3. Initialize the new crop and disease heads.
4. Train the multi-task model on the merged dataset.
5. Save a new checkpoint, for example:
   `model/checkpoints/hierarchical_best_model.pth`.
6. Add a model-architecture/version field to the checkpoint metadata.
7. Update inference to select the hierarchical checkpoint when configured.

The old model can remain available through a configuration switch during rollout.

## 9. Required code changes

### Model

Update `model/architecture.py` to add a multi-task model with:

- Shared MobileNetV2 backbone
- Crop classification head
- Disease classification head
- Multi-label symptom classification head
- `get_last_conv_layer()` support for Grad-CAM
- Raw-logit outputs for crop and disease heads, plus symptom logits

### Dataset and training

Update `model/train.py` to:

- Build crop labels from canonical disease labels
- Return crop, disease, and optionally masked symptom targets
- Compute weighted crop/disease/symptom multi-task loss
- Report crop accuracy, disease accuracy, joint accuracy, and per-symptom metrics
- Save all label mappings and symptom-label provenance in checkpoint metadata

### Inference

Update `app/inference.py` to:

- Load both mappings
- Apply softmax independently to both heads
- Apply sigmoid independently to symptom logits
- Generate hierarchical prediction fields
- Preserve existing disease explanation behavior
- Support Grad-CAM for disease and selected symptom logits

### API and frontend

Update the `/predict` response handling and UI to display:

```text
Crop: Tomato — 99%
Disease: Early Blight — 98%
```

The frontend should tolerate responses from both the old flat model and the new
hierarchical model during the migration period.

### Tests

Add tests for:

- Correct crop extraction for every canonical disease class
- No disease-to-crop mapping conflicts
- Model output shapes
- Multi-task loss computation
- Correct hierarchical JSON response
- Low crop-confidence behavior
- Backward compatibility of existing explanation fields

## 10. Evaluation metrics

The new model must be evaluated at three levels:

1. Crop accuracy and macro-F1
2. Disease accuracy and macro-F1
3. Joint accuracy: both crop and disease are correct
4. Symptom micro/macro-F1, per-symptom AUROC, and average precision

Additional reporting should include:

- Per-crop disease accuracy
- Tomato-only disease accuracy
- Confusion matrix for visually similar diseases
- Calibration of crop and disease confidence
- Calibration and coverage of symptom confidence
- Performance against the current 87-class baseline
- PlantDoc and other held-out dataset performance where available
- Disease performance with and without symptom supervision

The primary success criterion should be disease macro-F1 and joint accuracy, not
confidence values alone. A displayed `99%` must represent a calibrated probability,
not merely the largest softmax score.

## 11. Data risks and safeguards

### Class imbalance

The merged dataset is heavily imbalanced. Tomato has 49,201 images, while some crop
groups have substantially fewer images. Use weighted sampling or class-weighted
losses carefully, and report macro metrics alongside overall accuracy.

### Label ambiguity

Some canonical names contain multiple underscore-separated words. Crop mappings must
be explicit and validated rather than inferred with an unsafe string split.

### Shared disease names

The same disease name can occur on multiple crops, such as Early Blight. The disease
class must remain crop-specific where the current taxonomy is crop-specific:
`tomato_early_blight` and `potato_early_blight` are different classes.

### Shortcut learning

The crop head may learn background or dataset-source shortcuts. Evaluate on held-out
sources and use the existing Grad-CAM and attention-audit tooling to verify that the
model is using plant evidence.

### Confidence propagation

If crop confidence is low, the API should expose that uncertainty instead of forcing
the result into a confident crop → disease chain.

### Symptom-label reliability

Symptom annotations may be subjective, incomplete, or absent. Track annotator/source,
label provenance, and an unknown state per symptom. Never convert missing symptom
labels into negative labels. Hold out an expert-reviewed symptom set for validation.

### Crop-aware gating failure

Hard-masking disease classes based on the crop head can amplify a crop mistake. Start
with independent heads and consistency-aware re-ranking. Only enable hard gating when
crop confidence exceeds a validated threshold; otherwise preserve the global disease
ranking and expose uncertainty.

### Production rollback and drift

Version the architecture, vocabularies, loss weights, thresholds, and training-data
snapshot together. Keep the flat classifier as a rollback path and monitor crop
accuracy, disease macro-F1, symptom coverage, abstention rate, and confusion-pair drift.

## 12. Implementation sequence

### Phase 1: metadata and baseline

- Generate and validate the disease-to-crop mapping.
- Add a label audit script and tests.
- Record current flat-model metrics as the baseline.

### Phase 2: multi-task model

- Implement the shared backbone and crop, disease, and symptom heads.
- Update the dataset target format.
- Add weighted multi-task training.
- Add symptom-label masking, provenance checks, and class-balanced symptom loss.
- Save all mappings with the checkpoint.

### Phase 3: inference integration

- Add hierarchical prediction fields to the API.
- Add calibrated, explicitly auxiliary symptom evidence to the API.
- Preserve the existing explanation pipeline.
- Add crop and disease display to the frontend.

### Phase 4: validation and rollout

- Compare against the flat baseline.
- Compare disease-only, crop-auxiliary, and crop-plus-symptom ablations.
- Evaluate calibration and held-out sources.
- Enable crop-conditioned disease scoring only if it improves results.
- Keep the flat checkpoint as a rollback option.

## 13. Final determination

The current datasets are sufficient for the crop-aware portion of this architecture.
A separate crop model is not required. A production symptom head additionally requires
reviewed multi-label symptom annotations; disease labels and folder names alone are
insufficient. The target production implementation is a single multi-task model with
a shared backbone and crop, disease, and symptom heads, trained with explicit label
provenance and a rollback-compatible deployment path.

The main limitation is that this requires retraining the model architecture; the
existing single-head checkpoint cannot directly produce a genuine independently
trained crop probability.
