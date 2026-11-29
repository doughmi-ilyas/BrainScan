from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = (224, 224)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
MODEL_PATH = Path("models/brain_scan.keras")

_model_cache = {}


def preprocess(image_rgb):
    """Resize an RGB image (H, W, 3 uint8) to the model input: (1, 224, 224, 3) in [0, 1]."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB image with 3 channels, got shape {image.shape}")
    image = cv2.resize(image, IMAGE_SIZE).astype(np.float32) / 255.0
    return np.expand_dims(image, axis=0)


def load_image(image_path):
    """Read an image file and return it as RGB."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Image cannot be read: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_model(model_path=MODEL_PATH):
    """Load the Keras model once and reuse it. TensorFlow is imported only here."""
    key = str(model_path)
    if key not in _model_cache:
        import tensorflow as tf

        _model_cache[key] = tf.keras.models.load_model(model_path)
    return _model_cache[key]


def predict_array(image_rgb, model=None):
    """Return the predicted class and confidence for an RGB array (no temp file)."""
    model = model if model is not None else load_model()
    probabilities = np.asarray(model.predict(preprocess(image_rgb), verbose=0))[0]
    class_index = int(np.argmax(probabilities))
    return CLASS_NAMES[class_index], float(probabilities[class_index])


def predict_image(image_path, model_path=MODEL_PATH, model=None):
    """Return the predicted class and confidence for one image file."""
    if model is None:
        model = load_model(model_path)
    return predict_array(load_image(image_path), model)


if __name__ == "__main__":
    image_path = input("Path of the MRI image: ").strip()
    predicted_class, confidence = predict_image(image_path)
    print(f"Prediction: {predicted_class}")
    print(f"Confidence: {confidence:.2%}")
