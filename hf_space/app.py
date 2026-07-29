import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

MODEL_REPO = os.getenv("MODEL_REPO", "GRK2012/cambium")
MODEL_FILE = hf_hub_download(MODEL_REPO, "model.onnx")
LABEL_FILE = hf_hub_download(MODEL_REPO, "idx_to_class.json")
SESSION = ort.InferenceSession(MODEL_FILE, providers=["CPUExecutionProvider"])
LABELS = json.loads(Path(LABEL_FILE).read_text())

def predict(image):
    if image is None:
        return {}
    image = Image.fromarray(image).convert("RGB").resize((257, 257))
    left = (257 - 224) // 2
    image = image.crop((left, left, left + 224, left + 224))
    x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    x = np.transpose(x, (2, 0, 1))[None, ...]
    logits = SESSION.run(["logits"], {"pixel_values": x})[0][0]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    order = np.argsort(probabilities)[::-1][:3]
    return {LABELS.get(str(int(i)), f"class_{i}"): float(probabilities[i]) for i in order}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Leaf image"),
    outputs=gr.Label(num_top_classes=3, label="Predictions"),
    title="Cambium Plant Disease Classifier",
    description="CPU ONNX Runtime inference. Research use only.",
)

if __name__ == "__main__":
    demo.launch()
