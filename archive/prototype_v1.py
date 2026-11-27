import math
import os
import librosa
import pennylane as qml
from pennylane import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write

script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "trained_weights.npy")
config_path = os.path.join(script_dir, "config.json")


def record_audio(file_name, duration=3, fs=16000):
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


def process_audio(file_path):
    """Load audio, extract 4 MFCCs, and normalize to a unit vector."""
    # Step 1: Acquire and discretize the signal at 16 kHz (Nyquist-Shannon theorem)
    discretized_signal, sample_rate = librosa.load(file_path, sr=16000)

    # Step 2: Extract 4 MFCC features using the Mel frequency scale
    mfcc_matrix = librosa.feature.mfcc(y=discretized_signal, sr=sample_rate, n_mfcc=4)
    feature_vector = np.mean(mfcc_matrix, axis=1)

    # Step 3: Normalize to unit length for quantum amplitude encoding (Born rule)
    normalized_vector = feature_vector / np.linalg.norm(feature_vector)

    return normalized_vector


# Dynamic data capture
print("--- PREPARING TRAINING DATA ---")

word_1 = input("\nEnter the word for CLASS 1 (e.g. 'ON'): ")
input(f"Press ENTER when ready to record '{word_1}'...")
file_class_1 = record_audio("class1.wav")
vec_class_1 = process_audio(file_class_1)

word_2 = input("\nEnter the word for CLASS 2 (e.g. 'OFF'): ")
input(f"Press ENTER when ready to record '{word_2}'...")
file_class_2 = record_audio("class2.wav")
vec_class_2 = process_audio(file_class_2)


# Steps 4 to 7: Quantum architecture
num_qubits = math.ceil(math.log2(len(vec_class_1)))
device = qml.device("default.qubit", wires=num_qubits)

num_layers = 10  # Circuit depth

# Initial rotation angles between 0 and 2*pi across the Bloch sphere
initial_weights = np.array(
    np.random.random((num_layers, num_qubits)) * 2 * np.pi,
    requires_grad=True
)


@qml.qnode(device)
def quantum_circuit(classical_data, ansatz_weights):
    """Encode features with amplitude embedding and apply basic entangler layers."""
    qml.AmplitudeEmbedding(features=classical_data, wires=range(num_qubits), pad_with=0.0)
    qml.BasicEntanglerLayers(weights=ansatz_weights, wires=range(num_qubits))
    return qml.expval(qml.PauliZ(0))


def mean_squared_error(true_labels, predictions):
    """Compute Mean Squared Error (MSE) between target labels and predictions."""
    error = sum((t - p) ** 2 for t, p in zip(true_labels, predictions)) / len(true_labels)
    return error


def cost_function(weights, data_x, labels_y):
    """Evaluate the circuit on all samples and return the MSE cost."""
    predictions = [quantum_circuit(x, weights) for x in data_x]
    return mean_squared_error(labels_y, predictions)


optimizer = qml.AdamOptimizer(stepsize=0.4)
print("\nAdam optimizer and cost functions initialized.")


# Step 8: Training loop
epochs = 500
training_data = [vec_class_1, vec_class_2]
target_labels = np.tensor([1.0, -1.0], requires_grad=False)

if os.path.exists(model_path):
    print("\nSaved model found on disk!")
    current_weights = np.tensor(np.load(model_path), requires_grad=True)

    option = input("Do you want to fine-tune the current model? (y/n): ")
    if option.lower() == "y":
        print("--- Running Quick Fine-Tuning ---")
        extra_epochs = 20
        for epoch in range(extra_epochs):
            current_weights, current_cost = optimizer.step_and_cost(
                lambda w: cost_function(w, training_data, target_labels),
                current_weights
            )
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1:2d} | Loss (Cost): {current_cost:.4f}")
        np.save(model_path, current_weights)
        print("Model updated and saved!")
else:
    print("Starting training from scratch (this will take longer)...")
    current_weights = initial_weights

    for epoch in range(epochs):
        current_weights, current_cost = optimizer.step_and_cost(
            lambda w: cost_function(w, training_data, target_labels),
            current_weights
        )

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:3d} | Loss (Cost): {current_cost:.4f}")

    np.save(model_path, current_weights)
    print(f"Model saved successfully to: {model_path}!")


# Step 9: Evaluation and final prediction
print("\n--- Final Results ---")
input(f"Press ENTER and say '{word_1}' or '{word_2}' to test the model...")

test_file = record_audio("test_recording.wav")
test_vector = process_audio(test_file)

final_prediction = quantum_circuit(test_vector, current_weights)

print("\n=============================================")
print(f"Quantum expectation value: {final_prediction:.4f}")

if final_prediction > 0:
    print(f"CLASSIFICATION: Class 1 detected ---> '{word_1.upper()}' <---")
else:
    print(f"CLASSIFICATION: Class 2 detected ---> '{word_2.upper()}' <---")
print("=============================================\n")
