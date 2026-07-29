"""Compare two PlantDoc prediction reports and summarize confusion pairs."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return {r["filename"]: r for r in csv.DictReader(f)}


def summarize(rows):
    evaluated = [r for r in rows.values() if r.get("true_label") and r.get("predicted_label")]
    errors = [r for r in evaluated if r["true_label"] != r["predicted_label"]]
    pairs = Counter((r["true_label"], r["predicted_label"]) for r in errors)
    return {
        "evaluated": len(evaluated),
        "errors": len(errors),
        "accuracy": (len(evaluated) - len(errors)) / max(len(evaluated), 1),
        "confusion_pairs": [
            {"true": a, "predicted": b, "count": n}
            for (a, b), n in pairs.most_common()
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--output", default="model/field_run_comparison.json")
    a = p.parse_args()
    baseline, candidate = read(a.baseline), read(a.candidate)
    common = sorted(set(baseline) & set(candidate))
    b = {k: baseline[k] for k in common}
    c = {k: candidate[k] for k in common}
    changed = [
        {"filename": k, "baseline": b[k]["predicted_label"], "candidate": c[k]["predicted_label"],
         "true": c[k]["true_label"], "improved": c[k]["predicted_label"] == c[k]["true_label"] and b[k]["predicted_label"] != b[k]["true_label"]}
        for k in common if b[k]["predicted_label"] != c[k]["predicted_label"]
    ]
    result = {"common_images": len(common), "baseline": summarize(b), "candidate": summarize(c), "changed_predictions": changed}
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
