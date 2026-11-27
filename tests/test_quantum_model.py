import numpy as np
import pytest

from src.audio_processing import SAMPLE_RATE, extract_mfcc_features
from src.quantum_model import (
    WEIGHTS_SHAPE,
    create_initial_weights,
    load_model,
    predict_sample,
    save_model,
    train_classifier,
)


def make_unit_vector(seed=0):
    """Create a normalized 8-element feature vector."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=8).astype(np.float64)
    return vec / np.linalg.norm(vec)


def make_tone_features(frequency_hz):
    """Extract normalized MFCC features from a synthetic sine wave."""
    time_axis = np.linspace(0, 1.0, SAMPLE_RATE, endpoint=False)
    signal = (0.5 * np.sin(2 * np.pi * frequency_hz * time_axis)).astype(np.float32)
    return extract_mfcc_features(signal, sample_rate=SAMPLE_RATE)


def test_predict_sample_output_in_range():
    features = make_unit_vector(seed=1)
    weights = create_initial_weights(seed=42)

    output = predict_sample(features, weights)

    assert isinstance(output, float)
    assert -1.0 <= output <= 1.0


def test_create_initial_weights_is_reproducible():
    weights_a = create_initial_weights(seed=42)
    weights_b = create_initial_weights(seed=42)

    assert weights_a.shape == WEIGHTS_SHAPE
    assert np.allclose(weights_a, weights_b)


def test_train_classifier_reduces_loss_on_synthetic_tones():
    low_tone = make_tone_features(300)
    high_tone = make_tone_features(2000)

    features_list = [low_tone, low_tone, high_tone, high_tone]
    labels = [1.0, 1.0, -1.0, -1.0]

    trained_weights, cost_history, _ = train_classifier(
        features_list=features_list,
        labels=labels,
        epochs=25,
        seed=42
    )

    assert trained_weights.shape == WEIGHTS_SHAPE
    assert len(cost_history) >= 2
    assert cost_history[-1] < cost_history[0]


def test_save_and_load_model_roundtrip(tmp_path):
    weights_path = tmp_path / "weights.npy"
    config_path = tmp_path / "config.json"

    original_weights = np.array(create_initial_weights(seed=7), dtype=np.float64)
    save_model(original_weights, "YES", "NO", str(weights_path), str(config_path))

    loaded_weights, loaded_config = load_model(str(weights_path), str(config_path))

    assert np.allclose(loaded_weights, original_weights)
    assert loaded_config == {"class_1": "YES", "class_2": "NO"}


def test_load_model_rejects_wrong_shape(tmp_path):
    weights_path = tmp_path / "bad_weights.npy"
    config_path = tmp_path / "config.json"

    wrong_weights = np.zeros((10, 2), dtype=np.float64)
    save_model(wrong_weights, "YES", "NO", str(weights_path), str(config_path))

    with pytest.raises(ValueError, match="shape"):
        load_model(str(weights_path), str(config_path))
