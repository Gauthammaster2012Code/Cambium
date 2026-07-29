"""Benchmark a deployed Hugging Face image-classification endpoint.

Examples:
  python scripts/benchmark_huggingface_endpoint.py --endpoint https://...endpoints.huggingface.cloud
  python scripts/benchmark_huggingface_endpoint.py --model GRK2012/cambium

The endpoint/model can also be supplied as HF_ENDPOINT_URL. Authentication is
read from the cached Hugging Face login, or HF_TOKEN when set.
"""
import argparse, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def choose_image(seed):
    directory = ROOT / "data/raw/PlantDoc/TEST"
    images = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if not images:
        raise FileNotFoundError(f"No images found in {directory}")
    return random.Random(seed).choice(images)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default=None, help="Endpoint URL or HF model ID")
    p.add_argument("--model", default="GRK2012/cambium", help="HF model ID when --endpoint is omitted")
    p.add_argument("--image", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--timeout", type=float, default=120)
    args = p.parse_args()
    try:
        from huggingface_hub import InferenceClient
    except ImportError as exc:
        raise SystemExit("Install dependency first: pip install huggingface_hub") from exc

    target = args.endpoint or __import__("os").environ.get("HF_ENDPOINT_URL") or args.model
    image = Path(args.image).resolve() if args.image else choose_image(args.seed)
    client = InferenceClient(model=target, timeout=args.timeout)
    timings, outputs = [], []
    image_bytes = image.read_bytes()
    for _ in range(args.runs):
        start = time.perf_counter()
        try:
            output = client.image_classification(image_bytes)
        except StopIteration as exc:
            raise SystemExit(
                "Hugging Face returned no inference provider for this model. "
                "GRK2012/cambium is a model repository, not an active inference service. "
                "Deploy it as an Inference Endpoint and rerun with --endpoint "
                "https://YOUR-ENDPOINT.endpoints.huggingface.cloud."
            ) from exc
        except Exception as exc:
            raise SystemExit(f"Hugging Face inference failed for {target}: {exc}") from exc
        timings.append((time.perf_counter() - start) * 1000)
        outputs.append([{"label": item.label, "score": item.score} for item in output])
    result = {
        "target": target,
        "image": str(image),
        "runs": args.runs,
        "latency_ms": {"mean": round(sum(timings) / len(timings), 2), "min": round(min(timings), 2), "max": round(max(timings), 2)},
        "response": outputs[-1],
    }
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
