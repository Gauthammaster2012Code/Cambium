"""Export the trained classifier and metadata as a Hugging Face model repo.

Usage:
  python scripts/export_huggingface.py --output hf_model
  huggingface-cli upload <user>/<repo> hf_model
"""
import argparse, json, shutil
from pathlib import Path
import torch
from model.architecture import build_model, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="model/checkpoints/best_model.pth")
    p.add_argument("--output", default="hf_model")
    args = p.parse_args()
    out = (ROOT / args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    idx_path = ROOT / "model/checkpoints/idx_to_class.json"
    idx = json.loads(idx_path.read_text())
    model = build_model(len(idx), dropout=0.2, pretrained=False)
    load_checkpoint(model, str(ROOT / args.checkpoint), "cpu")
    torch.save(model.state_dict(), out / "pytorch_model.bin")
    shutil.copy2(idx_path, out / "idx_to_class.json")
    (out / "config.json").write_text(json.dumps({"architecture":"mobilenet_v2","num_classes":len(idx),"image_size":224}, indent=2))
    (out / "README.md").write_text("# Plant Disease MobileNetV2\n\nImage classifier exported from Project AI Plant Disease Detector. Send raw image bytes to the deployed endpoint.\n")
    print(f"Exported {len(idx)} classes to {out}")

if __name__ == "__main__": main()
