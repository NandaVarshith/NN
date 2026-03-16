import json
import os

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

MODEL_PATH = "final_plant_species_model.keras"
CLASS_NAMES_PATH = "class_names.json"
IMG_SIZE = 300
TOP_K = 3

app = Flask(__name__)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(f"Class names file not found: {CLASS_NAMES_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)


def preprocess_image(file_storage):
    image = Image.open(file_storage.stream).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


@app.get("/")
def home():
    return send_from_directory(".", "index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file found. Use field name 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        input_tensor = preprocess_image(image_file)
        probs = model.predict(input_tensor, verbose=0)[0]

        top_indices = np.argsort(probs)[-TOP_K:][::-1]
        top_predictions = [
            {"class": class_names[int(idx)], "confidence": float(probs[int(idx)])}
            for idx in top_indices
        ]

        best_idx = int(np.argmax(probs))
        response = {
            "predicted_class": class_names[best_idx],
            "confidence": float(probs[best_idx]),
            "top_predictions": top_predictions,
        }
        return jsonify(response)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
