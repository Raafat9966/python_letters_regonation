# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

A small offline Streamlit app that recognizes handwritten English letters (A-Z) using a CNN trained on the EMNIST Letters dataset. Three files make up the whole pipeline:

- `train_model.py` — downloads EMNIST Letters via `tensorflow_datasets`, builds/trains the CNN, and saves `letter_model.keras` + `label_map.txt`.
- `preprocess.py` — image preprocessing pipeline shared conceptually with training (grayscale, crop/center, resize to 28×28, normalize, orient white-on-black) and used directly by the app at inference time.
- `app.py` — Streamlit UI with two input tabs (draw on canvas / upload image) that loads `letter_model.keras` and predicts.

## Commands

```bash
# Setup (venv already exists at .venv/ in this repo)
source .venv/bin/activate
pip install -r requirements.txt

# Train the model (downloads ~500MB EMNIST dataset on first run, takes 5-15 min)
python train_model.py

# Run the app
streamlit run app.py   # http://localhost:8501
```

There is no test suite, linter, or build step configured in this repo.

## Architecture notes

**Preprocessing must match between training and inference.** EMNIST images are white letters on a black background, normalized to [0, 1]. `preprocess.py`'s `preprocess_image()` pipeline (grayscale → crop to bounding box + re-center into a padded square → resize to 28×28 → normalize → invert-if-needed via `ensure_white_on_black`) exists specifically to convert arbitrary canvas/upload input into that same format. If you change how training data is normalized/oriented in `train_model.py`, `preprocess.py` needs to stay in sync or predictions will be wrong.

**Label indexing:** EMNIST Letters labels are 1-indexed (1=A … 26=Z) coming out of `tfds`; `train_model.py` subtracts 1 to get 0-indexed labels matching `LABELS = [chr(ord("A") + i) for i in range(26)]` used in `app.py` and the `label_map.txt` written after training.

**Inference-time test-time augmentation (TTA):** `app.py`'s `_tta_probabilities()` runs the model over the input rotated at multiple angles (0°, ±5°, ±10°, ±15°) and averages the softmax outputs before taking top-3. This is inference-only — it is not part of the training pipeline — and is meant to compensate for the freehand rotation variance of canvas-drawn letters.

**Model artifacts (`letter_model.keras`, `label_map.txt`) are checked into the repo**, not gitignored, so `app.py` can run without retraining. If you retrain, these files will change and should be committed if the update is intended to ship.

**No `.gitignore` exists at the repo root** — `.venv/` and `__pycache__/` happen to be untracked already; be careful not to `git add` them wholesale (avoid `git add -A`/`git add .`).
