import librosa
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write

# Audio acquisition and feature extraction settings
SAMPLE_RATE = 16000
DURATION_SECONDS = 3
SILENCE_THRESHOLD = 0.08
N_MFCC = 8
TRIM_TOP_DB = 30
MIN_TRIMMED_SAMPLES = 100


def record_audio(file_path, duration=DURATION_SECONDS, sample_rate=SAMPLE_RATE):
    """Record mono audio from the microphone and save it as a WAV file."""
    num_samples = int(duration * sample_rate)
    recording = sd.rec(
        num_samples,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        latency="high"
    )
    sd.wait()
    write(file_path, sample_rate, recording)
    return file_path


def load_audio(file_path, sample_rate=SAMPLE_RATE):
    """Load an audio file and resample it to the target sample rate."""
    signal, sr = librosa.load(file_path, sr=sample_rate)
    return signal, sr


def check_volume(signal, threshold=SILENCE_THRESHOLD):
    """Return whether the signal peak amplitude is above the silence threshold."""
    if len(signal) == 0:
        return False, 0.0

    max_volume = float(np.max(np.abs(signal)))
    is_valid = max_volume >= threshold
    return is_valid, max_volume


def clean_signal(signal, top_db=TRIM_TOP_DB):
    """Trim leading/trailing silence and normalize the peak amplitude to 1."""
    trimmed, _ = librosa.effects.trim(signal, top_db=top_db)

    if len(trimmed) < MIN_TRIMMED_SAMPLES:
        trimmed = signal

    normalized = librosa.util.normalize(trimmed)
    return normalized


def extract_mfcc_features(cleaned_signal, sample_rate=SAMPLE_RATE, n_mfcc=N_MFCC):
    """Extract a unit-norm MFCC feature vector ready for amplitude embedding."""
    # An empty or all-zero signal has no audio content (librosa's dB floor
    # would otherwise turn silence into a constant non-zero MFCC pattern).
    if len(cleaned_signal) == 0 or np.max(np.abs(cleaned_signal)) == 0:
        return None

    mfcc_matrix = librosa.feature.mfcc(
        y=cleaned_signal,
        sr=sample_rate,
        n_mfcc=n_mfcc
    )

    # Average over time frames to get one fixed-size vector per recording
    feature_vector = np.mean(mfcc_matrix, axis=1)

    # Use float64 so the vector norm stays very close to 1
    feature_vector = np.array(feature_vector, dtype=np.float64)
    feature_vector = feature_vector - np.mean(feature_vector)

    magnitude = np.linalg.norm(feature_vector)

    # A zero vector cannot be normalized into a valid quantum state
    if magnitude < 1e-12:
        return None

    return feature_vector / magnitude


def process_audio_file(file_path, sample_rate=SAMPLE_RATE):
    """Load, clean, and extract normalized MFCC features from a WAV file."""
    signal, sr = load_audio(file_path, sample_rate=sample_rate)
    cleaned = clean_signal(signal)
    return extract_mfcc_features(cleaned, sample_rate=sr)
