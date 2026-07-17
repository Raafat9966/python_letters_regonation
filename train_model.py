"""
train_model.py
--------------
Trains a CNN on the EMNIST Letters dataset and saves the model.

EMNIST Letters (via tensorflow_datasets):
  - 26 classes (A-Z, case-insensitive)
  - Labels are 1-indexed (1=A … 26=Z), so we subtract 1 to get 0-indexed.
  - Images are 28x28 grayscale.
  - IMPORTANT: unlike plain MNIST, tfds's EMNIST images are stored rotated 90°
    anti-clockwise and mirrored relative to how a human would draw the
    character (this is documented in tfds's own EMNIST description and is a
    well-known gotcha). preprocess.py feeds the model correctly-oriented,
    human-drawn input, so training data must be corrected with tf.transpose
    to match — otherwise the model learns a rotated/mirrored alphabet that
    never appears at inference time.

Run:
    python train_model.py
"""

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, regularizers
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ── Settings ──────────────────────────────────────────────────────────────────
MODEL_PATH = "letter_model.keras"
EPOCHS = 40
BATCH_SIZE = 64
NUM_CLASSES = 26  # A-Z
L2_WEIGHT = 1e-4

# ── 1. Load EMNIST Letters via tensorflow_datasets ────────────────────────

# tfds downloads and caches the dataset automatically
(ds_train_raw, ds_test_raw), info = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True,   # returns (image, label) tuples
    with_info=True,
)

def fix_orientation(image, label):
    """Undo EMNIST's stored 90° rotation + mirror so images match the
    human-friendly orientation that canvas drawings/uploads are already in."""
    image = tf.transpose(image, perm=[1, 0, 2])
    return image, label

ds_train_raw = ds_train_raw.map(fix_orientation)
ds_test_raw = ds_test_raw.map(fix_orientation)

def tfds_to_numpy(dataset):
    """Convert a tf.data.Dataset of (image, label) to numpy arrays."""
    images, labels = [], []
    for img, lbl in dataset:
        images.append(img.numpy())
        labels.append(lbl.numpy())
    return np.array(images), np.array(labels)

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

# print(f"  Training samples  : {len(x_train)}")
# print(f"  Validation samples: {len(x_val)}")
# print(f"  Test samples      : {len(x_test)}")

# One-hot encode for label-smoothed categorical cross-entropy (kept as a
# separate step so the integer labels above stay available for stratify
# and for the classification report at the end).
y_train_oh = to_categorical(y_train, NUM_CLASSES)
y_val_oh = to_categorical(y_val, NUM_CLASSES)
y_test_oh = to_categorical(y_test, NUM_CLASSES)

# ── 3. Build CNN ───────────────────────────────────────────────────────────────
def conv_block(x, filters):
    reg = regularizers.l2(L2_WEIGHT)
    x = layers.Conv2D(filters, (3, 3), padding="same",
                       kernel_initializer="he_normal", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, (3, 3), padding="same",
                       kernel_initializer="he_normal", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    return x

def build_model():
    inputs = tf.keras.Input(shape=(28, 28, 1))

    # Augmentation only active during training — teaches the model to handle
    # slight rotations/shifts/scales that occur when drawing on a canvas.
    x = layers.RandomRotation(0.1)(inputs)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.RandomZoom(0.1)(x)

    x = conv_block(x, 32)    # 28x28 -> 14x14
    x = conv_block(x, 64)    # 14x14 -> 7x7
    x = conv_block(x, 128)   # 7x7   -> 3x3

    # Classifier head — global average pooling (instead of Flatten+Dense)
    # keeps the parameter count small and generalises better on a dataset
    # this size, since it doesn't learn a per-pixel-position weight matrix.
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(L2_WEIGHT))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs, name="letter_cnn")

model = build_model()
model.summary()

# ── 4. Compile & Train ─────────────────────────────────────────────────────────
model.compile(
    optimizer="adam",
    # Label smoothing softens one-hot targets (e.g. 0.96/0.04 instead of 1/0),
    # which helps with EMNIST letters that are inherently ambiguous in a
    # single character (I/l, O/Q, U/V, ...) and reduces overconfident errors.
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"],
)

callbacks = [
    # Stop early if validation accuracy stops improving for 5 epochs
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    # Halve the learning rate when validation loss plateaus
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
]

history = model.fit(
    x_train, y_train_oh,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(x_val, y_val_oh),
    callbacks=callbacks,
)

# ── 5. Evaluate on test set ────────────────────────────────────────────────────
test_loss, test_acc = model.evaluate(x_test, y_test_oh, verbose=0)
# print(f"\nTest accuracy: {test_acc * 100:.2f}%")

# Per-letter breakdown so systematically confused letters (e.g. I/l, O/Q, U/V)
# are easy to spot instead of only seeing one aggregate accuracy number.
y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
letters = [chr(ord("A") + i) for i in range(NUM_CLASSES)]
class_ids = list(range(NUM_CLASSES))
# print("\nPer-letter classification report:")
# print(classification_report(y_test, y_pred, labels=class_ids, target_names=letters, digits=3))

conf_mat = confusion_matrix(y_test, y_pred, labels=class_ids)
# print("Most confused letter pairs (true -> predicted, count):")
confusions = []
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        if i != j and conf_mat[i, j] > 0:
            confusions.append((conf_mat[i, j], letters[i], letters[j]))
for count, true_letter, pred_letter in sorted(confusions, reverse=True)[:10]:
    print(f"  {true_letter} -> {pred_letter}: {count}")

# ── 6. Save model ─────────────────────────────────────────────────────────────
model.save(MODEL_PATH)
# print(f"Model saved to {MODEL_PATH}")

# Save label mapping as a plain text file for reference
label_map = {i: chr(ord("A") + i) for i in range(26)}
with open("label_map.txt", "w") as f:
    for idx, letter in label_map.items():
        f.write(f"{idx}: {letter}\n")
