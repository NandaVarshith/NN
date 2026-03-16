# Plant Species Classifier

End-to-end image classification project that distinguishes five plant species (`apple`, `banana`, `grape`, `mango`, `tomato`). It provides a full workflow: dataset organization, transfer-learning training pipeline, saved Keras models, a Flask prediction API, and a minimal web UI for manual validation.

## Project Structure
- `train.py` – multi-phase EfficientNetB3 training script with heavy augmentations and on-the-fly train/validation split.
- `dataset/` – image folders per class. Banana images live under `fruits/`; mango images under `leaves/`; other classes may use their own subfolders. A helper script `dataset/apple/combine_folders.py` can merge alternate source folders while avoiding filename collisions.
- `final_plant_species_model.keras` / `best_plant_model.keras` – saved Keras models (final epoch and best validation accuracy, respectively).
- `class_names.json` – class order used during training/inference.
- `validate_server.py` – Flask app that loads the trained model and exposes prediction + health endpoints.
- `index.html` – lightweight UI that posts an uploaded image to the API and shows top-3 confidences.
- `venv/` – local Python 3.10 virtual environment (optional to reuse; see setup below).

## Model & Training
- Backbone: `EfficientNetB3` pretrained on ImageNet, input 300×300.
- Head: global average pooling → batch norm → 512-ReLU dense → 0.5 dropout → softmax over detected classes.
- Augmentations: rescale 1/255, rotation ±35°, width/height shifts 15%, zoom 30%, shear 20%, horiz/vert flips, brightness 0.6–1.4; validation split 15%.
- Training phases (all in `train.py`):
  1) Freeze backbone, Adam lr 1e-3, 10 epochs.
  2) Unfreeze last 120 layers, Adam lr 1e-4, 15 epochs.
  3) Unfreeze last 200 layers, Adam lr 1e-5, 10 epochs.
- Callbacks: `ModelCheckpoint` saves `best_plant_model.keras`; `EarlyStopping` (patience 5, restore best); `ReduceLROnPlateau` (factor 0.3, patience 3).
- Outputs: updated `class_names.json`, final weights `final_plant_species_model.keras`, best validation checkpoint `best_plant_model.keras`.

## Dataset Expectations
```
dataset/
  apple/
    fruits/…
    leaves/…      # optional
  banana/
    fruits/…
  grape/
    …             # any subfolder layout
  mango/
    leaves/…
  tomato/
    …
```
Subfolder names themselves are ignored by Keras; class labels come from the top-level folders. Ensure images are RGB or convertible to RGB. If you have duplicate source folders (e.g., `fruits2`, `leaves2`), run `python dataset/apple/combine_folders.py` to merge safely.

## Local Setup
Option A (reuse bundled venv):  
`.\venv\Scripts\activate`

Option B (fresh environment):
1) `python -m venv .venv`
2) `.\.venv\Scripts\activate`
3) `pip install tensorflow flask pillow numpy`
   - If training on GPU, install the appropriate TensorFlow build for your hardware/driver.

Python version: 3.10.11 (see `venv/pyvenv.cfg`).

## Running Training
From repo root (ensure `dataset/` is populated as above):
```
python train.py
```
This will print detected classes, train through the three phases, and write `class_names.json`, `best_plant_model.keras`, and `final_plant_species_model.keras` in the project root.

## Serving the Model
Start the API:
```
python validate_server.py
```
Defaults: host `0.0.0.0`, port `5000`, debug off.

API endpoints:
- `GET /health` → `{"status": "ok"}`
- `POST /predict` (multipart form field `image`) → JSON:
  ```json
  {
    "predicted_class": "banana",
    "confidence": 0.87,
    "top_predictions": [
      {"class": "banana", "confidence": 0.87},
      {"class": "mango", "confidence": 0.08},
      {"class": "tomato", "confidence": 0.03}
    ]
  }
  ```

## Web UI
With the server running, open `http://127.0.0.1:5000` (serves `index.html`). The page lets you pick an image, preview it, and view the predicted class plus the top-3 confidences. Network errors are surfaced inline.

## Reproducibility Tips
- Keep the original class folder names; the numeric label order is captured in `class_names.json`.
- Augmentation and validation split are fixed in code; for deterministic runs set `seed` in `ImageDataGenerator` and `numpy.random`.
- Log training history if you need metrics; currently only callbacks are persisted.

## License
Not specified in the repository. Add a license file if you plan to distribute the model or dataset.
