import os
import json
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from src.audio_processing import (
    DURATION_SECONDS,
    N_MFCC,
    SAMPLE_RATE,
    SILENCE_THRESHOLD,
    check_volume,
    clean_signal,
    extract_mfcc_features,
    load_audio,
    record_audio,
)
from src.quantum_model import (
    NUM_LAYERS,
    NUM_QUBITS,
    WEIGHTS_SHAPE,
    load_model,
    predict_sample,
    save_model,
    train_classifier,
)

# =========================
# PATHS AND PAGE SETUP
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "trained_weights.npy")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
os.makedirs(RECORDINGS_DIR, exist_ok=True)

st.set_page_config(
    page_title="Quantum Voice Classification",
    page_icon="🎙️",
    layout="wide"
)

# Lightweight dark styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e5e7eb;
    }
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .info-card {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-left: 4px solid #60a5fa;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .info-card h3 {
        margin-top: 0;
        margin-bottom: 0.4rem;
        color: #f8fafc;
    }
    .info-card p {
        margin-bottom: 0;
        color: #cbd5e1;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# SESSION STATE HELPERS
# =========================

def init_session_state():
    """Initialize Streamlit session variables on first load."""
    if "training_features" not in st.session_state:
        st.session_state.training_features = []

    if "training_labels" not in st.session_state:
        st.session_state.training_labels = []

    if "class1_count" not in st.session_state:
        st.session_state.class1_count = 0

    if "class2_count" not in st.session_state:
        st.session_state.class2_count = 0

    if "last_recording_msg" not in st.session_state:
        st.session_state.last_recording_msg = None

    if "last_test_result" not in st.session_state:
        st.session_state.last_test_result = None


def reset_training_samples():
    """Clear all recorded training samples from the current session."""
    st.session_state.training_features = []
    st.session_state.training_labels = []
    st.session_state.class1_count = 0
    st.session_state.class2_count = 0
    st.session_state.last_recording_msg = None


def add_training_sample(file_path, class_number, word_name, target_label, max_samples):
    """Validate, extract MFCCs, and store one training sample from a WAV file."""
    count_key = "class1_count" if class_number == 1 else "class2_count"
    if st.session_state[count_key] >= max_samples:
        st.warning(f"Class {class_number} already reached the limit of {max_samples} samples.")
        return False

    signal, sr = load_audio(file_path)
    is_valid, max_volume = check_volume(signal)

    if not is_valid:
        st.error(f"Silence or low volume detected (peak: {max_volume:.4f}).")
        return False

    cleaned = clean_signal(signal)
    features = extract_mfcc_features(cleaned, sample_rate=sr)

    if features is None:
        st.error("Could not extract features from this audio. Please try another one.")
        return False

    st.session_state.training_features.append(features)
    st.session_state.training_labels.append(target_label)
    st.session_state[count_key] += 1
    st.session_state.last_recording_msg = (
        f"Saved Class {class_number} sample ({word_name}). Peak volume: {max_volume:.4f}"
    )
    return True


def record_training_sample(class_number, word_name, target_label, max_samples):
    """Record one training sample from the microphone and add it to the session."""
    count_key = "class1_count" if class_number == 1 else "class2_count"
    current_count = st.session_state[count_key]

    if current_count >= max_samples:
        st.warning(f"You already have all samples for Class {class_number}.")
        return

    file_name = f"class{class_number}_sample_{current_count}.wav"
    file_path = os.path.join(RECORDINGS_DIR, file_name)

    try:
        with st.spinner(f"Recording '{word_name}' ({DURATION_SECONDS} seconds)... Speak now."):
            record_audio(file_path)
    except Exception as error:
        st.error(f"Could not record audio: {error}")
        return

    if add_training_sample(file_path, class_number, word_name, target_label, max_samples):
        st.rerun()


def upload_training_samples(uploaded_files, class_number, word_name, target_label, max_samples):
    """Save and add uploaded WAV files as training samples for a class."""
    count_key = "class1_count" if class_number == 1 else "class2_count"
    added_any = False

    for uploaded_file in uploaded_files:
        current_count = st.session_state[count_key]
        if current_count >= max_samples:
            st.warning(f"Reached the limit of {max_samples} samples for Class {class_number}.")
            break

        file_name = f"class{class_number}_sample_{current_count}.wav"
        file_path = os.path.join(RECORDINGS_DIR, file_name)
        with open(file_path, "wb") as file:
            file.write(uploaded_file.getvalue())

        if add_training_sample(file_path, class_number, word_name, target_label, max_samples):
            added_any = True

    if added_any:
        st.session_state.last_recording_msg = (
            f"Added uploaded samples for Class {class_number} ({word_name})."
        )
        st.rerun()


# =========================
# TRAINING AND TESTING
# =========================

def run_training(class_1_name, class_2_name, epochs):
    """Train the quantum classifier and display the loss curve."""
    progress_bar = st.progress(0.0)
    status_box = st.empty()

    def handle_epoch(epoch_num, loss_value):
        progress_bar.progress(epoch_num / epochs)
        if epoch_num == 1 or epoch_num % 10 == 0:
            status_box.info(f"Epoch {epoch_num}/{epochs} | MSE Loss: {loss_value:.4f}")

    weights, cost_history, converged_epoch = train_classifier(
        features_list=st.session_state.training_features,
        labels=st.session_state.training_labels,
        epochs=epochs,
        on_epoch=handle_epoch
    )

    if converged_epoch is not None:
        progress_bar.progress(1.0)
        status_box.success(
            f"Stopped early at epoch {converged_epoch} (loss change below tolerance)."
        )

    save_model(weights, class_1_name, class_2_name, MODEL_PATH, CONFIG_PATH)

    st.success("Model trained and saved successfully.")
    st.subheader("Training Loss (MSE)")
    st.line_chart(cost_history)


def plot_raw_vs_cleaned(raw_signal, cleaned_signal, sample_rate):
    """Plot the raw recording next to the trimmed and normalized signal."""
    raw_time = np.linspace(0, len(raw_signal) / sample_rate, num=len(raw_signal))
    cleaned_time = np.linspace(0, len(cleaned_signal) / sample_rate, num=len(cleaned_signal))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 4.5), sharey=True)
    fig.patch.set_facecolor("#0b1120")

    ax1.set_facecolor("#111827")
    ax1.plot(raw_time, raw_signal, color="#f87171", linewidth=1.1)
    ax1.set_title("1. Raw Discretized Signal (16 kHz)", color="white", fontsize=11)
    ax1.set_ylabel("Amplitude", color="white")
    ax1.tick_params(colors="white")
    ax1.grid(True, alpha=0.15)

    ax2.set_facecolor("#111827")
    ax2.plot(cleaned_time, cleaned_signal, color="#34d399", linewidth=1.1)
    ax2.set_title("2. Conditioned Signal (Silence Trimming + Peak Normalization)", color="white", fontsize=11)
    ax2.set_xlabel("Time [seconds]", color="white")
    ax2.set_ylabel("Amplitude", color="white")
    ax2.tick_params(colors="white")
    ax2.grid(True, alpha=0.15)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def classify_audio_file(file_path, source_label):
    """Load an audio file, condition it, and store the prediction in session state."""
    st.session_state.last_test_result = None

    try:
        weights, config = load_model(MODEL_PATH, CONFIG_PATH)
    except FileNotFoundError:
        st.warning("No saved model found yet. Train a model first in the 'Train Model' tab.")
        return
    except ValueError as error:
        st.error(f"{error} Please train the model again.")
        return

    raw_signal, sr = load_audio(file_path)
    is_valid, max_volume = check_volume(raw_signal)

    if not is_valid:
        st.error(f"No clear voice detected (peak: {max_volume:.4f}). Please try another audio.")
        return

    cleaned = clean_signal(raw_signal)
    features = extract_mfcc_features(cleaned, sample_rate=sr)

    if features is None:
        st.error("Could not extract features from this recording. Please try another audio.")
        return

    prediction = predict_sample(features, weights)

    st.session_state.last_test_result = {
        "source_label": source_label,
        "max_volume": max_volume,
        "raw_signal": raw_signal,
        "cleaned_signal": cleaned,
        "sample_rate": sr,
        "prediction": prediction,
        "class_1_name": config["class_1"],
        "class_2_name": config["class_2"],
    }


def display_test_result(result):
    """Render the saved test prediction and conditioned signal plot."""
    st.success(
        f"Audio analyzed ({result['source_label']}) — Peak volume: {result['max_volume']:.4f}"
    )

    st.subheader("Signal Conditioning (DSP Stage)")
    plot_raw_vs_cleaned(
        result["raw_signal"],
        result["cleaned_signal"],
        result["sample_rate"],
    )

    prediction = result["prediction"]
    class_1_name = result["class_1_name"]
    class_2_name = result["class_2_name"]

    st.subheader("Classification Result")
    st.metric(label="Circuit Expectation Value <Z>", value=f"{prediction:.4f}")

    # Fixed decision threshold at 0.0
    if prediction > 0:
        st.success(f"Predicted Class 1: **{class_1_name.upper()}**")
        st.write(
            f"The expectation value is positive (> 0), so the model assigns it to "
            f"**{class_1_name.upper()}**."
        )
    else:
        st.success(f"Predicted Class 2: **{class_2_name.upper()}**")
        st.write(
            f"The expectation value is zero or negative (<= 0), so the model assigns it to "
            f"**{class_2_name.upper()}**."
        )


# =========================
# MAIN INTERFACE
# =========================

init_session_state()

st.title("🎙️ Quantum Voice Classifier")
st.write(
    "Local interface to train and test a binary voice classifier using MFCC features "
    "and a variational quantum circuit simulated in PennyLane."
)

tab_train, tab_test, tab_overview = st.tabs(
    ["Train Model", "Test Model", "System Overview"]
)


# -------------------------
# TAB 1: TRAIN MODEL
# -------------------------
with tab_train:
    st.header("Train a New Model")
    st.markdown(
        """
        <div class="info-card">
            <h3>Training Workflow</h3>
            <p>
                Record voice samples for two different words. Each recording is trimmed,
                normalized, converted into 8 MFCC features, and used to train the
                variational quantum circuit.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_name1, col_name2 = st.columns(2)
    with col_name1:
        class_1_name = st.text_input("Word for Class 1 (+1.0)", value="SI").strip().upper()
    with col_name2:
        class_2_name = st.text_input("Word for Class 2 (-1.0)", value="NO").strip().upper()

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        samples_per_class = st.number_input(
            "Samples per class",
            min_value=1,
            max_value=10,
            value=4,
            step=1
        )
    with col_cfg2:
        epochs = st.number_input(
            "Max training epochs",
            min_value=50,
            max_value=1000,
            value=500,
            step=50
        )

    if st.session_state.last_recording_msg:
        st.success(st.session_state.last_recording_msg)

    if not class_1_name or not class_2_name:
        st.error("Both class names must be filled in.")
    elif class_1_name == class_2_name:
        st.error("The two words must be different.")
    else:
        st.write("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader(f"Class 1: {class_1_name}")
            st.write(f"Samples: {st.session_state.class1_count}/{samples_per_class}")
            if st.button("Record Class 1 Sample"):
                record_training_sample(1, class_1_name, 1.0, samples_per_class)

            uploaded_c1 = st.file_uploader(
                f"Or upload .wav files for {class_1_name}",
                type=["wav"],
                accept_multiple_files=True,
                key="upload_c1"
            )
            if uploaded_c1 and st.button("Add Uploaded Class 1 Files"):
                upload_training_samples(uploaded_c1, 1, class_1_name, 1.0, samples_per_class)

        with col2:
            st.subheader(f"Class 2: {class_2_name}")
            st.write(f"Samples: {st.session_state.class2_count}/{samples_per_class}")
            if st.button("Record Class 2 Sample"):
                record_training_sample(2, class_2_name, -1.0, samples_per_class)

            uploaded_c2 = st.file_uploader(
                f"Or upload .wav files for {class_2_name}",
                type=["wav"],
                accept_multiple_files=True,
                key="upload_c2"
            )
            if uploaded_c2 and st.button("Add Uploaded Class 2 Files"):
                upload_training_samples(uploaded_c2, 2, class_2_name, -1.0, samples_per_class)

        st.write("---")

        total_required = samples_per_class * 2
        total_recorded = len(st.session_state.training_features)
        st.write(f"Total samples: {total_recorded}/{total_required}")

        # st.progress only accepts values between 0.0 and 1.0
        st.progress(min(total_recorded / total_required, 1.0))

        c1_count = st.session_state.class1_count
        c2_count = st.session_state.class2_count
        too_many_samples = c1_count > samples_per_class or c2_count > samples_per_class
        both_classes_complete = c1_count == samples_per_class and c2_count == samples_per_class

        if too_many_samples:
            st.warning(
                "You have more samples than the current limit. "
                "Press 'Reset Samples' to start again."
            )
        elif both_classes_complete:
            if st.button("Train Model"):
                run_training(class_1_name, class_2_name, epochs)
        else:
            st.info("Add all samples for both classes before training.")

        if st.button("Reset Samples"):
            reset_training_samples()
            st.rerun()


# -------------------------
# TAB 2: TEST MODEL
# -------------------------
with tab_test:
    st.header("Test Saved Model")
    st.markdown(
        """
        <div class="info-card">
            <h3>Classification</h3>
            <p>
                Record a new voice sample or upload an existing WAV file. The app trims silence,
                extracts MFCC features, and evaluates the saved quantum model without modifying it.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_live, col_upload = st.columns(2)

    with col_live:
        st.subheader("Option 1: Live Microphone")
        if st.button("Record and Classify"):
            test_file_path = os.path.join(RECORDINGS_DIR, "test_recording.wav")
            try:
                with st.spinner(f"Recording test audio ({DURATION_SECONDS} seconds)... Speak now."):
                    record_audio(test_file_path)
            except Exception as error:
                st.error(f"Could not record audio: {error}")
            else:
                classify_audio_file(test_file_path, "Live microphone")

    with col_upload:
        st.subheader("Option 2: Existing WAV File")
        uploaded_file = st.file_uploader("Select a .wav file", type=["wav"])
        if uploaded_file is not None:
            if st.button("Classify Uploaded File"):
                upload_path = os.path.join(RECORDINGS_DIR, "uploaded_test.wav")
                with open(upload_path, "wb") as file:
                    file.write(uploaded_file.getvalue())
                classify_audio_file(upload_path, uploaded_file.name)

    if st.session_state.last_test_result is not None:
        st.write("---")
        display_test_result(st.session_state.last_test_result)


# -------------------------
# TAB 3: SYSTEM OVERVIEW
# -------------------------
with tab_overview:
    st.header("System Overview")

    st.subheader("1. Saved Model Status")
    col_status1, col_status2 = st.columns(2)

    with col_status1:
        if os.path.exists(MODEL_PATH):
            st.success("Weights file found")
            st.caption(f"Expected shape: {WEIGHTS_SHAPE}")
        else:
            st.warning("Weights file not found")
            st.caption("Train a model first.")

    with col_status2:
        if os.path.exists(CONFIG_PATH):
            st.success("Config file found")
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                st.json(json.load(f))
        else:
            st.warning("Config file not found")

    st.subheader("2. Signal Acquisition Parameters")
    total_samples = SAMPLE_RATE * DURATION_SECONDS
    sampling_period = 1 / SAMPLE_RATE
    nyquist_freq = SAMPLE_RATE / 2

    m1, m2, m3 = st.columns(3)
    m1.metric("Sample Rate", f"{SAMPLE_RATE} Hz")
    m2.metric("Recording Duration", f"{DURATION_SECONDS} s")
    m3.metric("Samples per Audio", f"{total_samples}")

    m4, m5, m6 = st.columns(3)
    m4.metric("Sampling Period", f"{sampling_period:.6f} s")
    m5.metric("Nyquist Frequency", f"{nyquist_freq:.0f} Hz")
    m6.metric("Silence Threshold", f"{SILENCE_THRESHOLD}")

    st.subheader("3. Quantum Circuit Parameters")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("MFCC Features", f"{N_MFCC}")
    q2.metric("Qubits", f"{NUM_QUBITS}")
    q3.metric("Amplitudes (2^n)", f"{2 ** NUM_QUBITS}")
    q4.metric("Entangling Layers", f"{NUM_LAYERS}")

    st.info(
        "The circuit runs on PennyLane's classical state-vector simulator (`default.qubit`), "
        "encoding the 8 normalized MFCC features into 3 qubits with Amplitude Embedding."
    )

    st.subheader("4. Sampling Illustration (Simulated Sine Wave)")
    t_cont = np.linspace(0, DURATION_SECONDS, 1000)
    y_cont = 0.65 * np.sin(2 * np.pi * 3 * t_cont) + 0.25 * np.sin(2 * np.pi * 9 * t_cont)

    t_disc = np.linspace(0, DURATION_SECONDS, 45)
    y_disc = 0.65 * np.sin(2 * np.pi * 3 * t_disc) + 0.25 * np.sin(2 * np.pi * 9 * t_disc)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111827")
    ax.plot(t_cont, y_cont, color="#60a5fa", linewidth=2, label="Simulated continuous signal")
    ax.stem(t_disc, y_disc, linefmt="#a78bfa", markerfmt="o", basefmt=" ")
    ax.set_title("Illustrative Example: Continuous vs. Sampled Signal", color="white", fontsize=12)
    ax.set_xlabel("Time [s]", color="white")
    ax.set_ylabel("Amplitude", color="white")
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.2)
    ax.legend(facecolor="#111827", edgecolor="#334155", labelcolor="white")

    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Project Paths"):
        st.code(f"Base dir:       {BASE_DIR}\nModel weights:  {MODEL_PATH}\nConfig file:    {CONFIG_PATH}\nRecordings dir: {RECORDINGS_DIR}")
