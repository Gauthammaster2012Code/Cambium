"""Smoke-test the real local inference pipeline on CPU."""
import argparse, os, json, time
from pathlib import Path
import torch
from PIL import Image
from app.inference import Predictor
from config.runtime import resolve_config_paths
import yaml

def main():
    p=argparse.ArgumentParser(); p.add_argument("image", required=True); args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    cfg=resolve_config_paths(yaml.safe_load((root/"config/config.yaml").read_text()), root)
    old=torch.cuda.is_available; torch.cuda.is_available=lambda: False
    Predictor._instance=None; start=time.perf_counter(); result=Predictor(cfg).predict(args.image)
    print(json.dumps({"status":"ok","device":"cpu","elapsed_ms":round((time.perf_counter()-start)*1000,2),"predicted_class":result.get("predicted_class"),"confidence":result.get("confidence")},indent=2))
if __name__ == "__main__": main()
