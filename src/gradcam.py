"""Grad-CAM: shows which regions of the MRI image pushed the CNN towards a class."""

import cv2
import numpy as np

from src.predict import preprocess


def normalize_heatmap(heatmap):
    """Keep positive values and scale to [0, 1]. An all-zero map stays all zeros."""
    heatmap = np.maximum(np.asarray(heatmap, dtype=np.float32), 0.0)
    peak = float(heatmap.max())
    return heatmap / peak if peak > 0 else heatmap


def overlay_heatmap(image_rgb, heatmap, alpha=0.4):
    """Blend a heatmap (values in [0, 1], any size) over an RGB uint8 image."""
    image = np.asarray(image_rgb, dtype=np.uint8)
    height, width = image.shape[:2]
    resized = cv2.resize(normalize_heatmap(heatmap), (width, height))
    colored = cv2.applyColorMap((resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    # Pixels with no positive attribution stay transparent: an empty map must not tint the scan blue.
    weight = alpha * (resized > 0).astype(np.float32)[..., None]
    blended = (1 - weight) * image.astype(np.float32) + weight * colored.astype(np.float32)
    return blended.clip(0, 255).astype(np.uint8)


def last_conv_layer_name(model):
    """Name of the last Conv2D layer of the model."""
    for layer in reversed(model.layers):
        if layer.__class__.__name__ == "Conv2D":
            return layer.name
    raise ValueError("The model has no Conv2D layer")


def gradcam_heatmap(image_rgb, model, class_index=None):
    """Return (heatmap in [0, 1], class_index) for one RGB image. Needs TensorFlow."""
    import tensorflow as tf

    batch = tf.convert_to_tensor(preprocess(image_rgb))
    conv_layer = model.get_layer(last_conv_layer_name(model))
    # Run the layers by hand so the conv output and the prediction share one graph.
    with tf.GradientTape() as tape:
        x = batch
        conv_output = None
        for layer in model.layers:
            x = layer(x)
            if layer is conv_layer:
                conv_output = x
                tape.watch(conv_output)
        if class_index is None:
            class_index = int(tf.argmax(x[0]))
        score = x[:, class_index]
    grads = tape.gradient(score, conv_output)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_output[0] * weights, axis=-1).numpy()
    return normalize_heatmap(heatmap), class_index
