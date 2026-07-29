"""
app/app.py
~~~~~~~~~~
Flask web application for the AI Plant Disease Detector demo.

Routes:
  GET  /                      → serves index.html
  POST /predict               → multipart image upload → ExplanationJSON
  GET  /precomputed/<case_id> → returns pre-computed fallback demo JSON
  GET  /heatmap/<filename>    → serves heatmap overlay image
  GET  /health                → {"status": "ok"}

Fallback chain (Gap 3 fix):
  The client-side app.js wraps /predict with a 30-second timeout and
  auto-falls back to /precomputed/<case_id> on any failure. This route
  exists as the explicit fallback target — it is NOT wired in server-side
  code (the fallback is entirely client-driven, which is safer for demos).
"""

import json
import os
import sys
import uuid
from pathlib import Path

import yaml
from dotenv import load_dotenv
from flask import (Flask, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)
from werkzeug.utils import secure_filename

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.inference import get_predictor
from model.architecture import WeightsNotFoundError
from config.runtime import resolve_config_paths
from app.connection import connection_mode, send_online

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

load_dotenv(Path(__file__).parent.parent / ".env")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

# Load config
_CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"
with open(_CONFIG_PATH) as f:
    CONFIG = resolve_config_paths(yaml.safe_load(f), _CONFIG_PATH.parent.parent)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
UPLOAD_DIR = Path(CONFIG["paths"].get("upload_tmp", "app/uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "configured_mode": connection_mode()})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept a multipart image upload, run full inference + EDM pipeline,
    return ExplanationJSON.

    On error (missing weights, OOM, etc.) returns a 500 with an error dict
    so the client-side fallback chain in app.js can detect the failure and
    switch to /precomputed/<case_id>.
    """
    if "image" not in request.files:
        return jsonify({"error": "No image field in request"}), 400

    file = request.files["image"]
    if file.filename == "" or not _allowed_file(file.filename):
        return jsonify({"error": "Invalid or missing file"}), 400

    # Save to temp file
    filename = secure_filename(f"{uuid.uuid4().hex}_{file.filename}")
    save_path = UPLOAD_DIR / filename
    file.save(str(save_path))

    try:
        # Offline always means the local Predictor; it never calls a remote endpoint.
        requested_mode = request.headers.get("X-Inference-Mode")
        if connection_mode(requested_mode) == "ONLINE":
            result = send_online(save_path, file.filename)
        else:
            predictor = get_predictor(CONFIG)
            result = predictor.predict(str(save_path))
            result["_source"] = "offline"
        return jsonify(result)

    except WeightsNotFoundError as e:
        return jsonify({
            "error": "Model weights not found",
            "detail": str(e),
            "_source": "error",
        }), 503

    except (RuntimeError, ValueError) as e:
        return jsonify({"error": str(e), "_source": "error"}), 503

    except Exception as e:
        app.logger.error(f"Inference error: {e}", exc_info=True)
        return jsonify({
            "error": "Inference failed",
            "detail": str(e),
            "_source": "error",
        }), 500

    finally:
        # Clean up uploaded file (images processed in-memory, not stored)
        try:
            os.remove(save_path)
        except OSError:
            pass


@app.route("/precomputed/<case_id>")
def precomputed(case_id: str):
    """
    Return a pre-computed ExplanationJSON for the given case_id.

    Valid case_ids: "demo1", "demo2", "demo3"
    This is the explicit fallback target called by app.js when /predict fails.
    """
    demo_path = Path(__file__).parent / "precomputed" / "demo_cases.json"
    if not demo_path.exists():
        return jsonify({"error": "Precomputed cases not found"}), 404

    with open(demo_path) as f:
        cases = json.load(f)

    if case_id not in cases:
        valid = [k for k in cases if not k.startswith("_")]
        return jsonify({"error": f"Unknown case_id. Valid: {valid}"}), 404

    result = cases[case_id]
    result["_source"] = "precomputed"
    return jsonify(result)


@app.route("/heatmap/<path:filename>")
def heatmap(filename: str):
    """Serve a generated heatmap overlay image."""
    return send_from_directory(str(UPLOAD_DIR), filename)


# ---------------------------------------------------------------------------
# Dev server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
