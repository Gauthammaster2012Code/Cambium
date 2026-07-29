"""
tests/test_data_consistency.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests: class_map.json label mapping correctness + cross-file
consistency between class_map.json, treatment_lookup.json, and
disease_vocab.json.

Per spec Section 8: "class_map.json label mapping correctness;
... treatment lookup returns expected entry for each disease_id."
"""


def test_class_map_has_no_unknown_placeholders(class_map):
    """
    Every value in class_map.json should be a hand-curated disease_id,
    not an auto-generated 'unknown_*' placeholder left over from a
    pipeline run against an unrecognised raw label.
    """
    unknowns = [v for v in class_map.values() if v.startswith("unknown_")]
    assert not unknowns, f"class_map.json has unresolved unknown_* entries: {unknowns}"


def test_class_map_values_are_lowercase_with_underscores(class_map):
    for raw_label, disease_id in class_map.items():
        assert disease_id == disease_id.lower(), (
            f"disease_id '{disease_id}' (from raw label '{raw_label}') is not lowercase"
        )
        assert " " not in disease_id, (
            f"disease_id '{disease_id}' contains a space; expected underscores"
        )


def test_every_disease_id_has_a_treatment_entry(class_map, treatment_lookup):
    """
    Every canonical disease_id produced by class_map.json must resolve to
    a treatment_lookup.json entry, or the ExplanationJSON's treatment field
    silently falls back to a generic placeholder for that class.
    """
    canonical_ids = set(class_map.values())
    missing = sorted(canonical_ids - set(treatment_lookup.keys()))
    assert not missing, f"disease_id(s) missing from treatment_lookup.json: {missing}"


def test_treatment_entries_have_required_fields(treatment_lookup):
    required_fields = {"display_name", "treatment", "cultural_practice", "notes"}
    for disease_id, entry in treatment_lookup.items():
        missing = required_fields - set(entry.keys())
        assert not missing, f"{disease_id} missing fields: {missing}"


def test_priority_crop_vocab_coverage(class_map, disease_vocab):
    """
    Per spec Section 13.2, Tomato -> Corn -> Pepper is the core in-scope
    crop priority order. The Symptom Translator vocabulary MUST cover every
    disease class for these three crops (non-priority crops like Apple,
    Grape, Potato are a disclosed scope gap, not a bug -- see README
    'Scope & Limitations').
    """
    priority_crops = ("tomato", "corn", "pepper")
    priority_disease_ids = {
        v for v in class_map.values() if v.split("_")[0] in priority_crops
    }
    missing = sorted(priority_disease_ids - set(disease_vocab.keys()))
    assert not missing, (
        f"In-scope priority-crop disease_id(s) missing from disease_vocab.json: {missing}"
    )


def test_confusion_pair_classes_exist_in_class_map(class_map, confusion_pairs):
    canonical_ids = set(class_map.values())
    for pair_key, entry in confusion_pairs.items():
        for side in ("class_a", "class_b"):
            assert entry[side] in canonical_ids, (
                f"confusion_pairs.json entry '{pair_key}' references "
                f"unknown disease_id '{entry[side]}'"
            )
