"""
preprocess.py
-------------
Helper functions for preparing images before feeding them into the model.
All input images are converted to the same format the model was trained on:
- grayscale, 28x28 pixels, pixel values in [0, 1], white letter on black background.
"""

import numpy as np
from PIL import Image
import cv2


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a numpy uint8 array."""
    return np.array(image)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image array to grayscale. Handles RGB, RGBA, and already-gray images."""
    if len(image.shape) == 2:
        return image  # already grayscale
    if image.shape[2] == 4:
        # RGBA → RGB first, then grayscale
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def crop_and_center(image: np.ndarray) -> np.ndarray:
    """
    Crop to the letter's bounding box, add margin, and center in a square
    so the result matches EMNIST's framing (letter fills most of the space).
    """
    rows = np.any(image > 10, axis=1)
    cols = np.any(image > 10, axis=0)

    if not rows.any() or not cols.any():
        return image

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    cropped = image[rmin:rmax + 1, cmin:cmax + 1]
    h, w = cropped.shape

    margin = max(h, w) // 4
    size = max(h, w) + 2 * margin

    square = np.zeros((size, size), dtype=image.dtype)
    y0 = (size - h) // 2
    x0 = (size - w) // 2
    square[y0:y0 + h, x0:x0 + w] = cropped
    return square


def resize_to_28(image: np.ndarray) -> np.ndarray:
    """Resize a grayscale image to 28x28 pixels."""
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)


def normalize(image: np.ndarray) -> np.ndarray:
    """Scale pixel values from [0, 255] to [0.0, 1.0]."""
    return image.astype("float32") / 255.0


def ensure_white_on_black(image: np.ndarray) -> np.ndarray:
    """
    EMNIST was trained with white letters on a black background.
    If the image looks like black letters on white (mean > 0.5), invert it.
    """
    if image.mean() > 0.5:
        image = 1.0 - image
    return image


def add_model_dims(image: np.ndarray) -> np.ndarray:
    """
    Reshape to (1, 28, 28, 1):
      - 1  → batch size of one image
      - 28, 28 → height, width
      - 1  → single grayscale channel
    """
    return image.reshape(1, 28, 28, 1)


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """
    Full preprocessing pipeline.
    Takes a PIL Image and returns a model-ready numpy array shaped (1, 28, 28, 1).
    """
    img = pil_to_numpy(pil_image)
    img = to_grayscale(img)
    img = crop_and_center(img)
    img = resize_to_28(img)
    img = normalize(img)
    img = ensure_white_on_black(img)
    img = add_model_dims(img)
    # print(f"Preprocessed dtype: {img}, min: {img.min()}, max: {img.max()}")
    return img


def is_blank(pil_image: Image.Image, threshold: float = 0.02) -> bool:
    """
    Return True if the image appears to be blank (nearly all one colour).
    Used to show a friendly message instead of a garbage prediction.
    """
    img = pil_to_numpy(pil_image)
    gray = to_grayscale(img).astype("float32") / 255.0
    return (gray.std() < threshold).item()
