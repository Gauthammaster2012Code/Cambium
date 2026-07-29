"""Build, validate, benchmark, and optionally upload the CPU ONNX model.

One command:
  python scripts/prepare_onnx_huggingface.py --repo-id USER/plant-disease-onnx

Without --repo-id this only creates and validates the export locally.
Requires: torch, torchvision, onnx, onnxruntime, huggingface_hub (upload only).
"""
import argparse, json, random, shutil, time
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Allow `python scripts/prepare_onnx_huggingface.py` from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.architecture import build_model, load_checkpoint

def choose_test_image(seed: int) -> Path:
    """Choose one reproducible random image from the PlantDoc TEST split."""
    test_dir = ROOT / "data" / "raw" / "PlantDoc" / "TEST"
    images = [p for p in test_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    if not images:
        raise FileNotFoundError(f"No images found in PlantDoc test directory: {test_dir}")
    return random.Random(seed).choice(sorted(images))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="model/checkpoints/best_model.pth")
    p.add_argument("--output", default="hf_onnx_model")
    p.add_argument("--repo-id", help="Optional HF model repo, e.g. user/repo")
    p.add_argument("--token", help="HF token; otherwise HF_TOKEN is used")
    p.add_argument("--image", help="Optional real image for an additional inference test")
    p.add_argument("--seed", type=int, default=42, help="Seed for selecting the random PlantDoc test image")
    p.add_argument("--runs", type=int, default=20)
    args = p.parse_args()
    try:
        import onnx, onnxruntime as ort
    except ImportError as e:
        raise SystemExit("Install ONNX dependencies first: pip install onnx onnxruntime") from e

    out = (ROOT / args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    selected_image = Path(args.image).resolve() if args.image else choose_test_image(args.seed)
    idx = json.loads((ROOT / "model/checkpoints/idx_to_class.json").read_text())
    model = build_model(len(idx), dropout=0.2, pretrained=False)
    load_checkpoint(model, str(ROOT / args.checkpoint), "cpu"); model.eval()
    sample = torch.randn(1, 3, 224, 224)
    with torch.inference_mode(): torch_out = model(sample).numpy()
    onnx_path = out / "model.onnx"
    torch.onnx.export(model, sample, onnx_path, input_names=["pixel_values"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(onnx_path))

    # Let ORT create an optimized, CPU-tuned graph (constant folding/fusions).
    optimized_path = out / "model_optimized.onnx"
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.optimized_model_filepath = str(optimized_path)
    session = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"pixel_values": sample.numpy()})[0]
    max_err = float(np.max(np.abs(torch_out - ort_out)))
    if max_err > 1e-3: raise RuntimeError(f"ONNX parity failed: max absolute error={max_err}")
    session = ort.InferenceSession(str(optimized_path), providers=["CPUExecutionProvider"])
    x = sample.numpy()
    for _ in range(5): session.run(["logits"], {"pixel_values": x})
    timings=[]
    for _ in range(args.runs):
        start=time.perf_counter(); session.run(["logits"], {"pixel_values": x}); timings.append((time.perf_counter()-start)*1000)

    if selected_image:
        tfm=transforms.Compose([transforms.Resize(257), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        image_x=tfm(Image.open(selected_image).convert("RGB")).unsqueeze(0).numpy()
        image_logits=session.run(["logits"], {"pixel_values": image_x})[0][0]
        image_result={"image":str(selected_image),"predicted_index":int(np.argmax(image_logits)),"confidence":float(np.exp(image_logits - image_logits.max()).max()/np.exp(image_logits-image_logits.max()).sum())}
    else: image_result=None
    shutil.copy2(ROOT / "model/checkpoints/idx_to_class.json", out / "idx_to_class.json")
    metadata={"runtime":"onnxruntime","device":"CPUExecutionProvider","input":"pixel_values","shape":[1,3,224,224],"max_abs_parity_error":max_err,"mean_latency_ms":float(np.mean(timings)),"p95_latency_ms":float(np.percentile(timings,95)),"image_test":image_result}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    readme = "---\nlanguage: en\nlibrary_name: onnxruntime\npipeline_tag: image-classification\ntags: [plant-disease, image-classification, onnx, onnxruntime, cpu-inference]\n---\n\n# Cambium Plant Disease Detector\n\nCPU-optimized MobileNetV2 image classifier exported to ONNX and validated with ONNX Runtime.\n\n## Model details\n\n- Runtime: ONNX Runtime\n- Execution provider: CPUExecutionProvider\n- Input: `pixel_values`, float32 NCHW tensor with shape `[1, 3, 224, 224]`\n- Preprocessing: RGB, resize to 257px, center crop to 224px, then ImageNet normalization.\n- Output: `logits`; map output indices using `idx_to_class.json`.\n\n## Intended use\n\nResearch and demonstration plant-disease image classification only. This is not a substitute for advice from a qualified agronomist or plant pathologist.\n\n## Files\n\n- `model.onnx`: portable ONNX model.\n- `model_optimized.onnx`: ONNX Runtime graph-optimized CPU model.\n- `idx_to_class.json`: output-index mapping.\n- `metadata.json`: parity and latency validation results.\n\n## Validation\n\nThe export script compares PyTorch and ONNX logits and fails if maximum absolute error exceeds `1e-3`. It also benchmarks CPU inference and records mean and p95 latency in `metadata.json`.\n"
    (out/"README.md").write_text(readme)
    print(json.dumps(metadata, indent=2))
    if args.repo_id:
        from huggingface_hub import HfApi
        api=HfApi(token=args.token)
        api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
        url=api.upload_folder(repo_id=args.repo_id, repo_type="model", folder_path=str(out), commit_message="Upload validated CPU ONNX Runtime model")
        print(json.dumps({"uploaded":url}, indent=2))

if __name__ == "__main__": main()
