import json
from pathlib import Path

import numpy as np
import tensorflow as tf


def test_model():
    base = Path(__file__).resolve().parent
    model = tf.keras.models.load_model(base / "best_plant_species_model.keras", compile=False)
    labels = json.loads((base / "species_labels.json").read_text(encoding="utf-8"))
    print("Model:", model.name)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Labels:", labels)
    assert model.input_shape == (None, 160, 160, 3)
    assert model.output_shape == (None, len(labels)) == (None, 5)
    predictions = model.predict(np.zeros((1, 160, 160, 3), dtype=np.float32), verbose=0)
    print("Predictions:", predictions)
    print("Probability sum:", predictions.sum())
    assert predictions.shape == (1, 5)
    assert np.all((predictions >= 0) & (predictions <= 1))
    np.testing.assert_allclose(predictions.sum(), 1.0, atol=1e-5)


if __name__ == "__main__":
    test_model()
