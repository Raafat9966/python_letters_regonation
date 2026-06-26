"""
train_model.py
--------------
Trains a simple CNN on the EMNIST Letters dataset and saves the model.

EMNIST Letters (via tensorflow_datasets):
  - 26 classes (A-Z, case-insensitive)
  - Labels are 1-indexed (1=A … 26=Z), so we subtract 1 to get 0-indexed.
  - Images are 28x28 grayscale, stored as white-on-black.

Run:
    python train_model.py
"""

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# ── Settings ──────────────────────────────────────────────────────────────────
MODEL_PATH = "letter_model.keras"
EPOCHS = 15
BATCH_SIZE = 128
NUM_CLASSES = 26  # A-Z

# ── 1. Load EMNIST Letters via tensorflow_datasets ────────────────────────────
print("Loading EMNIST Letters dataset (downloads ~500 MB on first run) …")

# tfds downloads and caches the dataset automatically
(ds_train_raw, ds_test_raw), info = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True,   # returns (image, label) tuples
    with_info=True,
)

def tfds_to_numpy(dataset):
    """Convert a tf.data.Dataset of (image, label) to numpy arrays."""
    images, labels = [], []
    for img, lbl in dataset:
        images.append(img.numpy())
        labels.append(lbl.numpy())
    return np.array(images), np.array(labels)

print("  Converting to numpy arrays …")
x_train_full, y_train_full = tfds_to_numpy(ds_train_raw)
x_test, y_test = tfds_to_numpy(ds_test_raw)

# ── 2. Preprocess ─────────────────────────────────────────────────────────────
def preprocess(x, y):
    # Normalise pixels to [0, 1]
    x = x.astype("float32") / 255.0
    # Ensure shape is (N, 28, 28, 1) — tfds already adds the channel dim
    if x.ndim == 3:
        x = x.reshape(-1, 28, 28, 1)
    # Labels are 1-indexed (1=A … 26=Z) → shift to 0-indexed (0=A … 25=Z)
    y = y.astype("int32") - 1
    return x, y

x_train_full, y_train_full = preprocess(x_train_full, y_train_full)
x_test, y_test = preprocess(x_test, y_test)

# Split off 10 % of training data as a validation set
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full,
    test_size=0.1, random_state=42, stratify=y_train_full,
)

print(f"  Training samples  : {len(x_train)}")
print(f"  Validation samples: {len(x_val)}")
print(f"  Test samples      : {len(x_test)}")

# ── 3. Build CNN ───────────────────────────────────────────────────────────────
def build_model():
    inputs = tf.keras.Input(shape=(28, 28, 1))

    # Augmentation only active during training — teaches the model to handle
    # slight rotations/shifts/scales that occur when drawing on a canvas.
    x = layers.RandomRotation(0.1)(inputs)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.RandomZoom(0.1)(x)

    # Block 1
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    # Classifier head
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs, name="letter_cnn")

model = build_model()
model.summary()

# ── 4. Compile & Train ─────────────────────────────────────────────────────────
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    # Stop early if validation accuracy stops improving for 3 epochs
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
    # Halve the learning rate when validation loss plateaus
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
]

print("\nTraining …")
history = model.fit(
    x_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(x_val, y_val),
    callbacks=callbacks,
)

# ── 5. Evaluate on test set ────────────────────────────────────────────────────
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc * 100:.2f}%")

# ── 6. Save model ─────────────────────────────────────────────────────────────
model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

# Save label mapping as a plain text file for reference
label_map = {i: chr(ord("A") + i) for i in range(26)}
with open("label_map.txt", "w") as f:
    for idx, letter in label_map.items():
        f.write(f"{idx}: {letter}\n")
print("Label map saved to label_map.txt")
