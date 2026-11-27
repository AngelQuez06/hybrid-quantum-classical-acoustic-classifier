import json
import os
import pennylane as qml
from pennylane import numpy as np

# Quantum circuit settings
NUM_QUBITS = 3          # 2^3 = 8 amplitudes (matches N_MFCC = 8)
NUM_LAYERS = 6          # Depth of the variational circuit
WEIGHTS_SHAPE = (NUM_LAYERS, NUM_QUBITS, 3)  # 3 rotation angles per qubit per layer
RANDOM_SEED = 42        # Fixed seed for reproducible training
DEFAULT_LEARNING_RATE = 0.08
CONVERGENCE_TOLERANCE = 1e-4

# Classical state-vector simulator
device = qml.device("default.qubit", wires=NUM_QUBITS)


@qml.qnode(device)
def quantum_circuit(features, weights):
    """Encode 8 classical features into 3 qubits and measure PauliZ on qubit 0."""
    qml.AmplitudeEmbedding(features=features, wires=range(NUM_QUBITS))
    qml.StronglyEntanglingLayers(weights=weights, wires=range(NUM_QUBITS))
    return qml.expval(qml.PauliZ(0))


def create_initial_weights(seed=RANDOM_SEED):
    """Create random initial rotation angles in [0, 2*pi)."""
    np.random.seed(seed)
    random_angles = np.random.random(WEIGHTS_SHAPE) * 2 * np.pi
    return np.array(random_angles, requires_grad=True)


def mean_squared_error(targets, predictions):
    """Compute the mean squared error between targets and circuit outputs."""
    squared_errors = [(target - pred) ** 2 for target, pred in zip(targets, predictions)]
    return sum(squared_errors) / len(targets)


def cost_function(weights, features_list, targets):
    """Evaluate the circuit on all training samples and return the MSE loss."""
    predictions = [quantum_circuit(features, weights) for features in features_list]
    return mean_squared_error(targets, predictions)


def train_classifier(
    features_list,
    labels,
    epochs=500,
    learning_rate=DEFAULT_LEARNING_RATE,
    seed=RANDOM_SEED,
    on_epoch=None
):
    """Train the variational quantum classifier with Adam.

    Returns:
        weights: Trained parameter array with shape WEIGHTS_SHAPE.
        cost_history: List of loss values per epoch.
        converged_epoch: Epoch number where early stopping triggered, or None.
    """
    optimizer = qml.AdamOptimizer(stepsize=learning_rate)
    input_vectors = [np.array(x, dtype=np.float64, requires_grad=False) for x in features_list]
    target_tensor = np.tensor(labels, requires_grad=False)

    current_weights = create_initial_weights(seed=seed)
    previous_cost = float("inf")
    cost_history = []
    converged_epoch = None

    for epoch in range(epochs):
        current_weights, current_cost = optimizer.step_and_cost(
            lambda w: cost_function(w, input_vectors, target_tensor),
            current_weights
        )

        cost_value = float(current_cost)
        cost_history.append(cost_value)

        if on_epoch is not None:
            on_epoch(epoch + 1, cost_value)

        if abs(previous_cost - cost_value) < CONVERGENCE_TOLERANCE:
            converged_epoch = epoch + 1
            break

        previous_cost = cost_value

    return current_weights, cost_history, converged_epoch


def predict_sample(features, weights):
    """Run the trained circuit on one feature vector and return a value in [-1, 1]."""
    feature_tensor = np.array(features, dtype=np.float64, requires_grad=False)
    weight_tensor = np.tensor(weights, requires_grad=False)
    return float(quantum_circuit(feature_tensor, weight_tensor))


def save_model(weights, class_1_name, class_2_name, weights_path, config_path):
    """Save trained weights and class names to disk."""
    np.save(weights_path, weights)

    config = {
        "class_1": class_1_name,
        "class_2": class_2_name
    }
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)


def load_model(weights_path, config_path):
    """Load and validate saved weights and class names from disk."""
    if not os.path.exists(weights_path) or not os.path.exists(config_path):
        raise FileNotFoundError("Model weights or config file not found.")

    weights = np.load(weights_path)
    if weights.shape != WEIGHTS_SHAPE:
        raise ValueError(
            f"Saved weights have shape {weights.shape}, "
            f"but this circuit requires {WEIGHTS_SHAPE}."
        )

    with open(config_path, "r", encoding="utf-8") as file:
        raw_config = json.load(file)

    # Support older config files that used Spanish keys
    class_1 = raw_config.get("class_1") or raw_config.get("nombre_1")
    class_2 = raw_config.get("class_2") or raw_config.get("nombre_2")

    if not class_1 or not class_2:
        raise ValueError("Config file is missing class names.")

    config = {
        "class_1": class_1,
        "class_2": class_2
    }
    return weights, config
