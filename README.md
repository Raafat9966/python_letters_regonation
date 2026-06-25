# Handwritten Letter Recognizer

A simple offline app that recognizes handwritten English letters (A-Z) using a CNN trained on the EMNIST Letters dataset.

## Project Structure

```
python_letters_regonation/
├── app.py            # Streamlit web app
├── train_model.py    # Train the CNN and save the model
├── preprocess.py     # Image preprocessing helpers
├── requirements.txt  # Python dependencies
├── README.md         # This file
├── letter_model.keras  # (generated after training)
└── label_map.txt       # (generated after training)
```

## Setup

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

This downloads the EMNIST dataset (~500 MB on first run) and trains the CNN.  
Training takes **5-15 minutes** depending on your hardware.

```bash
python train_model.py
```

Expected output at the end:
```
Test accuracy: ~92%
Model saved to letter_model.keras
```

### 4. Run the app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

## How to Use

**Draw tab** — Draw a capital letter on the black canvas and click **Predict**.  
**Upload tab** — Upload a PNG/JPG image of a handwritten letter.

The app shows:
- The predicted letter
- Top 3 predictions with confidence percentages

## How the Model Works

1. **Dataset** — EMNIST Letters: 145 600 training images, 26 classes (A-Z), 28×28 grayscale.
2. **Architecture** — Two convolutional blocks (Conv2D → BatchNorm → MaxPool → Dropout), followed by a dense classifier head with 256 units and a 26-way softmax output.
3. **Preprocessing** — Every input image is converted to grayscale, resized to 28×28, normalised to [0, 1], and inverted to white-on-black if necessary (to match EMNIST's format).
4. **Training** — Adam optimiser, sparse categorical cross-entropy loss, early stopping on validation accuracy, learning-rate reduction on plateau.

## Requirements

- Python 3.9 – 3.11
- TensorFlow 2.12+
- ~1 GB disk space (dataset cache + model)
