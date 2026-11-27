import numpy as np
from scipy.io.wavfile import write

from src.audio_processing import (
    N_MFCC,
    SAMPLE_RATE,
    check_volume,
    extract_mfcc_features,
    process_audio_file,
)


def make_sine_wave(frequency_hz, duration_seconds=1.0, sample_rate=SAMPLE_RATE, amplitude=0.5):
    """Create a synthetic sine wave for testing."""
    num_samples = int(duration_seconds * sample_rate)
    time_axis = np.linspace(0, duration_seconds, num_samples, endpoint=False)
    signal = amplitude * np.sin(2 * np.pi * frequency_hz * time_axis)
    return signal.astype(np.float32)


def test_check_volume_accepts_loud_signal():
    signal = make_sine_wave(440, amplitude=0.5)
    is_valid, peak = check_volume(signal)

    assert is_valid is True
    assert 0.45 <= peak <= 0.55


def test_check_volume_rejects_silence_and_empty():
    silent_signal = np.zeros(1600, dtype=np.float32)
    is_valid_silent, peak_silent = check_volume(silent_signal)

    assert is_valid_silent is False
    assert peak_silent == 0.0

    empty_signal = np.array([], dtype=np.float32)
    is_valid_empty, peak_empty = check_volume(empty_signal)

    assert is_valid_empty is False
    assert peak_empty == 0.0


def test_extract_mfcc_features_returns_unit_vector():
    signal = make_sine_wave(440, duration_seconds=1.0, amplitude=0.5)
    features = extract_mfcc_features(signal, sample_rate=SAMPLE_RATE)

    assert features is not None
    assert features.shape == (N_MFCC,)
    assert features.dtype == np.float64
    assert np.all(np.isfinite(features))
    assert np.isclose(np.linalg.norm(features), 1.0, atol=1e-6)


def test_extract_mfcc_features_returns_none_for_zero_signal():
    zero_signal = np.zeros(SAMPLE_RATE, dtype=np.float32)
    features = extract_mfcc_features(zero_signal, sample_rate=SAMPLE_RATE)

    assert features is None


def test_process_audio_file_resamples_44100_hz(tmp_path):
    wav_path = tmp_path / "tone_44100.wav"
    signal_44k = make_sine_wave(440, duration_seconds=1.0, sample_rate=44100, amplitude=0.5)
    write(str(wav_path), 44100, signal_44k)

    features = process_audio_file(str(wav_path))

    assert features is not None
    assert features.shape == (N_MFCC,)
    assert np.isclose(np.linalg.norm(features), 1.0, atol=1e-6)
