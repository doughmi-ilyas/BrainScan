import numpy as np
import pytest

from src.gradcam import normalize_heatmap, overlay_heatmap


def test_normalize_clips_negatives_and_scales():
    out = normalize_heatmap(np.array([[-2.0, 1.0], [2.0, 4.0]]))
    assert out.min() == 0.0 and out.max() == 1.0
    assert out[1, 1] == 1.0 and out[1, 0] == 0.5


def test_normalize_all_zero_stays_zero():
    assert normalize_heatmap(np.zeros((3, 3))).max() == 0.0


def test_overlay_keeps_image_shape_and_dtype():
    image = np.full((100, 80, 3), 128, dtype=np.uint8)
    out = overlay_heatmap(image, np.random.default_rng(0).random((7, 7)))
    assert out.shape == image.shape and out.dtype == np.uint8


def test_overlay_zero_heatmap_only_dims_image():
    image = np.full((20, 20, 3), 200, dtype=np.uint8)
    out = overlay_heatmap(image, np.zeros((4, 4)), alpha=0.0)
    assert (out == image).all()


def test_overlay_empty_heatmap_keeps_the_scan_unchanged():
    image = np.full((20, 20, 3), 200, dtype=np.uint8)
    out = overlay_heatmap(image, np.zeros((4, 4)))  # default alpha
    assert (out == image).all()


def test_gradcam_on_tiny_model():
    tf = pytest.importorskip("tensorflow")
    from src.gradcam import gradcam_heatmap, last_conv_layer_name

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(224, 224, 3)),
            tf.keras.layers.Conv2D(4, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(4),
            tf.keras.layers.Conv2D(8, 3, activation="relu"),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(4, activation="softmax"),
        ]
    )
    assert last_conv_layer_name(model) == model.layers[2].name
    image = np.random.default_rng(1).integers(0, 256, (150, 150, 3), dtype=np.uint8)
    heatmap, idx = gradcam_heatmap(image, model)
    assert heatmap.ndim == 2 and 0.0 <= heatmap.min() and heatmap.max() <= 1.0
    assert 0 <= idx < 4
