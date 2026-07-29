---
title: Cambium Plant Disease Classifier
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
---

# Cambium Plant Disease Classifier

Free CPU Hugging Face Space serving the ONNX Runtime model stored in [`GRK2012/cambium`](https://huggingface.co/GRK2012/cambium).

The Space downloads `model.onnx` and `idx_to_class.json` at startup and performs CPU image classification. It is intended for research and demonstration use only.
