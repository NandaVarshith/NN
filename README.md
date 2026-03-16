# Plant Species Classifier

Classifier for five plant categories (`apple`, `banana`, `grape`, `mango`, `tomato`) using TensorFlow EfficientNetB3. Includes:
- Training script with staged fine-tuning and strong augmentations.
- Saved weights (`final_plant_species_model.keras`, `best_plant_model.keras`).
- Flask inference API plus a small HTML client for manual testing.

## Project Map
```
train.py                     # Training pipeline
validate_server.py           # Flask API (predict + health) and static file server
index.html                   # Browser UI to upload an image and view predictions
class_names.json             # Label order captured during training
best_plant_model.keras       # Best checkpoint (large; tracked only if you add it)
final_plant_species_model.keras # Final weights (large; tracked only if you add it)
dataset/                     # Images grouped by class (tracked; see layout below)
venv/                        # Local virtualenv (tracked only if you add it)
requirements.txt             # Pinned runtime/training deps
.gitignore
```

## Requirements
- Python 3.10 (matches the bundled venv metadata)
- Optional GPU; TensorFlow falls back to CPU.
- Pinned deps (see `requirements.txt`):
  - `tensorflow==2.21.0`
  - `numpy==2.2.6`
  - `Pillow==12.1.1`
  - `Flask==3.1.3`

## Quickstart
```powershell
cd G:\plant_species_project
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset Layout (tracked)
Place images in per-class folders; subfolders inside a class are fine.
```
dataset/
  apple/
    fruits/...        # optional
    leaves/...
  banana/
    fruits/...
  grape/...
  mango/
    leaves/...
  tomato/...
```
`train.py` reads these folders, infers the class order, and writes `class_names.json`. Because `dataset/` is tracked now, be mindful of repo size.

## Training Pipeline
```powershell
.\.venv\Scripts\activate
python train.py
```
- Backbone: EfficientNetB3 (ImageNet weights), input 300×300.
- Augmentations: rescale 1/255; rotation ±35°; width/height shift 15%; zoom 30%; shear 20%; horiz/vert flips; brightness 0.6–1.4; validation split 15%.
- Phases:
  1) Freeze backbone, train head — 10 epochs, Adam 1e-3.
  2) Unfreeze last 120 layers — 15 epochs, Adam 1e-4.
  3) Unfreeze last 200 layers — 10 epochs, Adam 1e-5.
- Callbacks: `ModelCheckpoint` → `best_plant_model.keras`; `EarlyStopping` (patience 5, restore best); `ReduceLROnPlateau` (factor 0.3, patience 3).
- Final weights: `final_plant_species_model.keras`.

## Serving the Model
```powershell
.\.venv\Scripts\activate
python validate_server.py
```
Endpoints:
- `GET /health` → `{"status": "ok"}`
- `POST /predict` (multipart form field `image`) → JSON with predicted class, confidence, and top-3 list.
- `GET /` serves `index.html`.

Sample `curl`:
```bash
curl -X POST -F "image=@sample.jpg" http://127.0.0.1:5000/predict
```

## Web UI
Open `http://127.0.0.1:5000` after starting the server. The page lets you select an image, shows a preview, and renders top-3 confidences. Errors (e.g., server offline) are surfaced inline.

## Reproducibility & Tips
- Keep folder names stable; label order is stored in `class_names.json`.
- If you re-train, delete old `*.keras` files to avoid confusion.
- For smaller commits, consider storing large artifacts (models/data) in external storage and pulling them at runtime.

## Known Gaps
- No evaluation metrics are logged to disk; add a history logger if you need curves.
- No license file is provided; add one before sharing publicly.
