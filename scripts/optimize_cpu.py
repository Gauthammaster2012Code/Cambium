"""Create a CPU-friendly checkpoint using dynamic quantization and benchmark it."""
import argparse, json, time
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from model.architecture import build_model, load_checkpoint

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",default="model/checkpoints/best_model.pth"); p.add_argument("--output",default="model/checkpoints/cpu_quantized.pth"); p.add_argument("--classes",type=int,default=None); args=p.parse_args()
    root=Path(__file__).resolve().parents[1]; idx=json.loads((root/"model/checkpoints/idx_to_class.json").read_text()); n=args.classes or len(idx)
    model=build_model(n,dropout=0.2,pretrained=False); load_checkpoint(model,str(root/args.checkpoint),"cpu"); model.eval()
    quant=torch.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8); torch.save(quant.state_dict(),root/args.output)
    x=torch.randn(1,3,224,224); times=[]
    with torch.inference_mode():
        for _ in range(2): quant(x)
        for _ in range(5):
            t=time.perf_counter(); quant(x); times.append((time.perf_counter()-t)*1000)
    print(json.dumps({"status":"ok","device":"cpu","classes":n,"mean_ms":round(sum(times)/len(times),2),"output":str(root/args.output)},indent=2))

if __name__ == "__main__": main()
