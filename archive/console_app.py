import json
import os
import librosa
import pennylane as qml
from pennylane import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write

script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "trained_weights.npy")
config_path = os.path.join(script_dir, "config.json")

# Global system parameters
SILENCE_THRESHOLD = 0.08  # Threshold to detect silence or low background noise
N_MFCC = 8                # Number of acoustic features
NUM_QUBITS = 3            # 2^3 = 8 quantum amplitudes
NUM_LAYERS = 6            # Shallow circuit depth to help avoid barren plateaus
DURATION = 3              # Recording duration in seconds


def record_audio(file_name, duration=DURATION, fs=16000):
    """Record mono audio from the microphone and save it as a WAV file."""
    print(f"\nRECORDING... Speak now ({duration} seconds)...")
    # High latency reserves a larger buffer to avoid audio dropouts on Windows
    try:
        recording = sd.rec(
            int(duration * fs),
            samplerate=fs,
            channels=1,
            dtype="float32",
            latency="high"
        )
        sd.wait()
        print("Recording finished.")
        write(file_name, fs, recording)
        return file_name
    except Exception as error:
        print(f"Error while recording: {error}")
        return None


def validate_audio(file_path):
    """Check if the maximum amplitude of the recording is above the silence threshold."""
    raw_signal, _ = librosa.load(file_path, sr=16000)
    max_volume = np.max(np.abs(raw_signal))

    if max_volume < SILENCE_THRESHOLD:
        print(f"SILENCE OR LOW NOISE DETECTED (Volume: {max_volume:.4f})")
        return False
    else:
        print(f"Voice captured properly (Volume: {max_volume:.4f})")
        return True


def process_audio(file_path):
    """Load, trim, extract MFCCs, and normalize the feature vector."""
    # Step 1: Acquire and discretize the signal at 16 kHz (Nyquist-Shannon theorem)
    discretized_signal, sample_rate = librosa.load(file_path, sr=16000)
    cleaned_signal, _ = librosa.effects.trim(discretized_signal, top_db=30)
    if len(cleaned_signal) < 100:
        cleaned_signal = discretized_signal

    cleaned_signal = librosa.util.normalize(cleaned_signal)

    # Step 2: Extract 8 MFCC features based on the Mel scale
    mfcc_matrix = librosa.feature.mfcc(y=cleaned_signal, sr=sample_rate, n_mfcc=N_MFCC)
    feature_vector = np.mean(mfcc_matrix, axis=1)

    # Step 3: Center and normalize to unit length for quantum amplitude encoding
    feature_vector = feature_vector - np.mean(feature_vector)
    magnitude = np.linalg.norm(feature_vector)
    if magnitude == 0:
        magnitude = 1.0
    normalized_vector = feature_vector / magnitude

    return normalized_vector


# Steps 4 to 7: Quantum architecture
device = qml.device("default.qubit", wires=NUM_QUBITS)

# Initial rotation angles between 0 and 2*pi across the Bloch sphere
initial_weights = np.array(
    np.random.random((NUM_LAYERS, NUM_QUBITS, 3)) * 2 * np.pi,
    requires_grad=True
)


@qml.qnode(device)
def quantum_circuit(classical_data, ansatz_weights):
    """Encode features into amplitudes and apply strongly entangling layers."""
    qml.AmplitudeEmbedding(features=classical_data, wires=range(NUM_QUBITS), pad_with=0.0)
    qml.StronglyEntanglingLayers(weights=ansatz_weights, wires=range(NUM_QUBITS))
    return qml.expval(qml.PauliZ(0))


def mean_squared_error(true_labels, predictions):
    """Compute Mean Squared Error (MSE) between target labels and predictions."""
    error = sum((t - p) ** 2 for t, p in zip(true_labels, predictions)) / len(true_labels)
    return error


def cost_function(weights, data_x, labels_y):
    """Evaluate the circuit on all samples and return the MSE cost."""
    predictions = [quantum_circuit(x, weights) for x in data_x]
    return mean_squared_error(labels_y, predictions)


# Step 8: Training
def train_new_model():
    print("\n--- PREPARING TRAINING DATA ---")

    word_1 = input("\nEnter the word for CLASS 1 (+1.0): ").strip().upper()
    word_2 = input("Enter the word for CLASS 2 (-1.0): ").strip().upper()

    if word_1 == word_2:
        print("ERROR: The two words must be different for the model to learn.")
        return

    samples_per_class = 4
    training_data = []
    target_labels = []

    # Class 1
    print(f"\n--- Recording {samples_per_class} samples for '{word_1}' ---")
    recorded_count = 0
    while recorded_count < samples_per_class:
        input(f"Press ENTER to record sample {recorded_count + 1} of {samples_per_class}...")
        file_path = record_audio(f"temp_c1_{recorded_count}.wav")
        if validate_audio(file_path):
            training_data.append(process_audio(file_path))
            target_labels.append(1.0)
            recorded_count += 1
        else:
            print("Please speak louder and repeat the word.")

    # Class 2
    print(f"\n--- Recording {samples_per_class} samples for '{word_2}' ---")
    recorded_count = 0
    while recorded_count < samples_per_class:
        input(f"Press ENTER to record sample {recorded_count + 1} of {samples_per_class}...")
        file_path = record_audio(f"temp_c2_{recorded_count}.wav")
        if validate_audio(file_path):
            training_data.append(process_audio(file_path))
            target_labels.append(-1.0)
            recorded_count += 1
        else:
            print("Please speak louder and repeat the word.")

    optimizer = qml.AdamOptimizer(stepsize=0.08)
    epochs = 500
    labels_tensor = np.tensor(target_labels, requires_grad=False)

    current_weights = initial_weights
    previous_cost = 999.0

    print("\nStarting training from scratch with multiple samples...")
    for epoch in range(epochs):
        current_weights, current_cost = optimizer.step_and_cost(
            lambda w: cost_function(w, training_data, labels_tensor),
            current_weights
        )

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:3d} | Loss (Cost): {current_cost:.4f}")

        if abs(previous_cost - current_cost) <= 0.0001:
            if (epoch + 1) % 20 != 0 and epoch != 0:
                print(f"Epoch {epoch + 1:3d} | Loss (Cost): {current_cost:.4f}")
            print(f"Early stopping reached at epoch {epoch + 1}. Training finished.")
            break
        previous_cost = current_cost

    np.save(model_path, current_weights)
    config = {"class_1": word_1, "class_2": word_2}
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file)

    print("Weights saved successfully to: trained_weights.npy")


# Step 9: Model evaluation
def test_model():
    print("\n--- Final Results ---")

    if not os.path.exists(model_path) or not os.path.exists(config_path):
        print("No saved model found. Please train the model first (Option 1).")
        return

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    current_weights = np.tensor(np.load(model_path), requires_grad=False)

    word_1 = config["class_1"]
    word_2 = config["class_2"]

    input(f"Press ENTER and say '{word_1}' or '{word_2}' to test the model...")

    test_file = record_audio("test_recording.wav")

    if not validate_audio(test_file):
        print("No voice detected. Canceling prediction.")
        return

    print("Voice detected. Analyzing...")
    test_vector = process_audio(test_file)

    final_prediction = quantum_circuit(test_vector, current_weights)

    print("=============================================")
    print(f"Quantum expectation value: {final_prediction:.4f}")

    if final_prediction > 0:
        print(f"CLASSIFICATION: Class 1 detected ---> '{word_1.upper()}' <---")
    else:
        print(f"CLASSIFICATION: Class 2 detected ---> '{word_2.upper()}' <---")
    print("=============================================\n")


# Console menu
if __name__ == "__main__":
    while True:
        print("\n=== QUANTUM COMPUTING: VOICE CLASSIFICATION ===")
        print("1. Train new model (4 samples per class)")
        print("2. Test saved model")
        print("3. Exit")

        option = input("Choose an option: ")

        if option == "1":
            train_new_model()
        elif option == "2":
            test_model()
        elif option == "3":
            print("Closing system.")
            break
        else:
            print("Invalid option. Please try again.")
