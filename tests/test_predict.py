import numpy as np
import pytest

from src.predict import CLASS_NAMES, IMAGE_SIZE, predict_array, preprocess


class FakeModel:
    """Stands in for the Keras model: returns fixed probabilities, records the input."""

    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.seen_shape = None

    def predict(self, batch, verbose=0):
        self.seen_shape = batch.shape
        return np.array([self.probabilities])


def test_preprocess_shape_and_range():
    image = np.random.default_rng(0).integers(0, 256, (300, 180, 3), dtype=np.uint8)
    out = preprocess(image)
    assert out.shape == (1, *IMAGE_SIZE, 3)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_preprocess_rejects_grayscale():
    with pytest.raises(ValueError):
        preprocess(np.zeros((224, 224), dtype=np.uint8))


@pytest.mark.parametrize("index", range(4))
def test_predict_array_returns_argmax_class(index):
    probabilities = [0.05, 0.05, 0.05, 0.05]
    probabilities[index] = 0.85
    model = FakeModel(probabilities)
    label, confidence = predict_array(np.zeros((64, 64, 3), dtype=np.uint8), model=model)
    assert label == CLASS_NAMES[index]
    assert confidence == pytest.approx(0.85)
    assert model.seen_shape == (1, 224, 224, 3)
