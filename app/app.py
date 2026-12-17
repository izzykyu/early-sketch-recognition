"""Interactive early-sketch recognition demo for the Quick, Draw! project."""
from pathlib import Path
import io
import os

import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageDraw
from torchvision.models import mobilenet_v2

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CATEGORIES = ["bicycle", "airplane", "house", "cat", "tree", "car", "clock", "sun", "pizza", "basketball"]
IMG_SIZE = 128
MARGIN = 6
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def build_model(checkpoint: Path):
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CATEGORIES))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model


print(f"Loading trained models on {DEVICE}...")
baseline = build_model(MODEL_DIR / "baseline_seed0.pt")
prefix_model = build_model(MODEL_DIR / "truncation_seed0.pt")
print("Models loaded.")


def partial_strokes(strokes, frac):
    """Keep the first frac of total pen-path length in stroke/drawing order."""
    if frac >= 1.0:
        return strokes
    segments = [np.hypot(*np.diff(p, axis=0).T) if len(p) > 1 else np.zeros(0) for p in strokes]
    budget = frac * sum(float(s.sum()) for s in segments)
    out = []
    for points, lengths in zip(strokes, segments):
        if budget <= 0:
            break
        total = float(lengths.sum())
        if total <= budget:
            out.append(points)
            budget -= total
        else:
            cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
            k = max(int(np.searchsorted(cumulative, budget)), 1)
            step = cumulative[k] - cumulative[k - 1]
            t = (budget - cumulative[k - 1]) / step if step > 0 else 0.0
            out.append(np.vstack([points[:k], points[k - 1] + t * (points[k] - points[k - 1])]))
            budget = 0
    return out


def make_image(strokes, frac):
    """Match the notebook's 128x128 grayscale rendering and coordinate mapping."""
    image = Image.new("L", (IMG_SIZE, IMG_SIZE), 255)
    draw = ImageDraw.Draw(image)
    scale = (IMG_SIZE - 1 - 2 * MARGIN) / 255.0
    for points in partial_strokes(strokes, frac):
        p = np.asarray(points, dtype=np.float32)
        q = p * scale + MARGIN
        coords = [(float(x), float(y)) for x, y in q]
        if len(coords) == 1:
            x, y = coords[0]
            r = 1.5
            draw.ellipse([x-r, y-r, x+r, y+r], fill=0)
        elif len(coords) > 1:
            draw.line(coords, fill=0, width=3, joint="curve")
    return np.asarray(image)


def model_probabilities(model, image_array):
    image = image_array.astype(np.float32) / 255.0
    tensor = (np.repeat(image[None, :, :], 3, axis=0) - MEAN) / STD
    x = torch.from_numpy(tensor.astype(np.float32))[None].to(DEVICE)
    with torch.inference_mode():
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def parse_strokes(payload):
    raw = payload.get("strokes", [])
    if not isinstance(raw, list) or not raw:
        raise ValueError("Draw something on the canvas first.")
    strokes = []
    for stroke in raw:
        if not isinstance(stroke, list) or not stroke:
            continue
        pts = np.asarray([[float(p[0]), float(p[1])] for p in stroke], dtype=np.float32)
        if pts.ndim == 2 and pts.shape[1] == 2:
            strokes.append(pts)
    if not strokes or sum(len(s) for s in strokes) < 2:
        raise ValueError("Please draw a little more before predicting.")
    return strokes


app = Flask(__name__)


@app.get("/")
def home():
    return render_template("index.html", device=DEVICE)


@app.post("/predict")
def predict():
    try:
        payload = request.get_json(force=True)
        strokes = parse_strokes(payload)
        completion = float(payload.get("completion", 0.5))
        completion = min(1.0, max(0.1, completion))
        rendered = make_image(strokes, completion)
        base = model_probabilities(baseline, rendered)
        prefix = model_probabilities(prefix_model, rendered)

        def top_results(probabilities):
            indices = np.argsort(probabilities)[::-1][:3]
            return [{"label": CATEGORIES[int(i)], "confidence": float(probabilities[i])} for i in indices]

        return jsonify({
            "completion": completion,
            "baseline": top_results(base),
            "prefix": top_results(prefix),
            "note": "Predictions use the same ordered pen-path truncation and image preprocessing as the experiment."
        })
    except (ValueError, TypeError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/render")
def render_prefix():
    """Return the server-rendered partial sketch for a chosen completion fraction."""
    try:
        payload = request.get_json(force=True)
        strokes = parse_strokes(payload)
        completion = min(1.0, max(0.1, float(payload.get("completion", 0.5))))
        arr = make_image(strokes, completion)
        buffer = io.BytesIO()
        Image.fromarray(arr).save(buffer, format="PNG")
        buffer.seek(0)
        return send_file(buffer, mimetype="image/png")
    except (ValueError, TypeError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 7860)), debug=False)
