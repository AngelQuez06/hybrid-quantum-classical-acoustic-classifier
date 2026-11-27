# Hybrid Quantum-Classical Acoustic Classifier

A hybrid quantum-classical voice command classification system that combines classical Digital Signal Processing (DSP) with a Variational Quantum Classifier (VQC) built with PennyLane and Streamlit.

## Overview & Objective

The system bridges classical audio engineering and quantum machine learning in an end-to-end pipeline. Instead of feeding raw audio directly into a quantum processor, classical signal processing isolates key acoustic features and compresses them into a compact representation that fits naturally into a small quantum register. A parameterized quantum circuit is then trained via a classical optimization loop to separate and classify two spoken commands.

## How It Works

The pipeline runs in two connected stages—a classical signal-processing frontend and a quantum variational backend:

```text
Audio (Mic / .wav) ─▶ DSP (16 kHz, Trim -30 dB, 8 MFCC, L2 Norm) ─▶ Quantum Circuit (3 qubits, 6 layers) ─▶ <Z> ─▶ Class 1 / Class 2
```

1. **Audio Acquisition & Volume Check:** Captures 3 seconds of mono audio from the microphone at 16,000 Hz (satisfying the Nyquist-Shannon sampling criterion for speech components up to 8,000 Hz), or loads existing `.wav` files in both **Train Model** and **Test Model**. Silent recordings below a peak amplitude threshold of `0.08` are rejected.
2. **Signal Conditioning:** Trims leading and trailing silence (`top_db=30`) and normalizes peak amplitude to remove background noise and volume variations.
3. **Acoustic Feature Extraction (MFCC):** Converts the cleaned audio into the frequency domain and extracts 8 Mel-Frequency Cepstral Coefficients (MFCCs) averaged over time. The vector is centered and normalized to unit Euclidean length (`float64`) to satisfy the normalization constraint required by quantum probability amplitudes.
4. **Quantum State Preparation:** Maps the 8 normalized features into the $2^3 = 8$ basis-state amplitudes of a 3-qubit register using `AmplitudeEmbedding`.
5. **Variational Quantum Circuit & Measurement:** Evolves the quantum state through 6 layers of `StronglyEntanglingLayers` (rotations across $R_x, R_y, R_z$ and cyclic CNOT entanglement) on PennyLane's `default.qubit` simulator, then measures the expectation value $\langle \sigma_z(0) \rangle$ on the first qubit.
6. **Hybrid Optimization & Inference:** Optimizes the 54 circuit parameters using Mean Squared Error (MSE) loss and `AdamOptimizer` against `+1.0` and `-1.0` class targets (with a fixed random seed for repeatability). During inference, expectation values $> 0$ map to Class 1 and values $\le 0$ map to Class 2.

## Architecture Summary

- `app.py`: Interactive Streamlit interface for recording or uploading `.wav` samples, training the model, running predictions, and inspecting signal metrics.
- `src/audio_processing.py`: Audio capture, amplitude validation, silence trimming, normalization, and MFCC feature extraction.
- `src/quantum_model.py`: PennyLane QNode definition, weight initialization, hybrid training loop, inference, and model persistence.
- `tests/`: Automated unit tests using synthetic signals and temporary audio files (`pytest.ini`).
- `trained_weights.npy` & `config.json`: Saved model weights (`(6, 3, 3)`) and class names (default saved model trained on Spanish words `SI` / `NO`).
- `archive/`: Earlier console/prototype scripts kept for reference.
- `recordings/`: Local `.wav` recordings (ignored by Git).

## Demo & Screenshots


1. **Class 1 prediction (e.g., `SI`):** Raw vs. conditioned signal plot and positive `<Z>` expectation value.
![Class 1 Prediction](assets/test_si.png)

2. **Class 2 prediction (e.g., `NO`):** Raw vs. conditioned signal plot and negative `<Z>` expectation value.
![Class 2 Prediction](assets/test_no.png)

3. **Short workflow GIF:** Recording/uploading samples in *Train Model* and classifying in *Test Model*.
![Workflow Demo](assets/demo.gif)

## Setup and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the web interface:

```bash
streamlit run app.py
```

Run the test suite (no microphone required):

```bash
pip install pytest
pytest
```

## Current Limitations & Future Work

- **Classical State-Vector Simulation:** Execution currently runs on PennyLane's `default.qubit` simulator rather than physical quantum hardware.
- **Binary & Forced-Choice Decision Boundary:** The classifier separates two target commands using a strict threshold at `0`. Adding a neutral rejection band around zero (e.g., `[-0.3, +0.3]`) would help filter out-of-distribution noise or unrecognized words.
- **Temporal Averaging:** Averaging MFCCs across time frames compresses the feature vector to fit 3 qubits, discarding sequential phonetic order.
- **Dataset & Benchmarking Scope:** Trained on small live-recorded sets per class without a separate held-out evaluation split or classical baseline comparison yet. Scaling to multi-qubit registers and multi-observable measurements would enable multi-class command recognition.

## Authors & Context

Developed as part of the *Signals and Systems* course (Faculty of Engineering, Universidad La Salle México):

- **Angel Santiago Quezada Tapia** ([@AngelQuez06](https://github.com/AngelQuez06))
- **Marlon Sebastian Molina Rodríguez** ([@Setzedich](https://github.com/Setzedich))
- **Luis Gabriel Buendía Cortés**