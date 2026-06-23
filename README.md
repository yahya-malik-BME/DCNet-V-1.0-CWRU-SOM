# DCNet-V1.0

**A Biologically Inspired Discrimination Network**

---

## Overview

DCNet (Discrimination Cell Network) is a biologically inspired neural network model designed to study local learning, sparse neural representations, and stability-aware memory mechanisms — without relying on backpropagation in its core representation layer.

This repository provides a clean, single-layer, CPU-only implementation of DCNet, suitable for:

- Understanding biologically motivated learning rules
- Small-scale experiments on MNIST-like datasets

> **Note:** This version focuses on clarity and stability, not performance or GPU acceleration.

---

## Key Features

### Discrimination Layer (DL)
- Hebbian / Anti-Hebbian–style local learning
- No gradient backpropagation
- Sparse, non-negative neuron activations

### Activity Optimization
- Pluggable neural activity optimization strategies
- Activity is solved to satisfy consistency between feedforward input and neuron correlation structure
- Current implementations include:
  - **Least-squares solver**
  - **Approximate inverse-matrix solver**
  - **Iterative optimization–based solver**

### Review Mechanism (Memory Replay)
- Stability-aware activation caching
- Replay trains only the readout layer

---

## Repository Structure

```
DCNet-V1.0/
├── biologicalClassifier.py      # Main model (DL + Readout + Review)
├── train.py                     # Training entry point (MNIST example)
├── test.py                      # Optional test
├── core/
│   ├── abstract.py              # Base Initializer / Organizer interfaces
│   ├── activations.py           # LayerThresholding
│   ├── initializers.py          # Dataset-based PCA initializer
│   ├── layers.py                # ActivityOptimizerInverseMatrix
│   ├── layers_iter.py           # IterativeActivityOptimizer
│   ├── layers_update.py         # ActivityOptimizerLeastSquares
│   └── weight_monitor.py        # Weight drift & stability detection
├── modules/
│   ├── discrimination.py        # DiscriminationModule
│   ├── readout.py               # Linear readout head
│   └── activation_cache.py      # Review activation cache
└── utils/
    ├── transformations.py       # Input transforms
    ├── utils.py                 # Random seed, helpers
    └── visualizers.py           # Optional visualization tools
```

---

## Installation

**Requirements**
- Python ≥ 3.9
- PyTorch ≥ 1.12
- torchvision

```bash
pip install torch torchvision tqdm
```

---

## Quick Start (MNIST)

**1. Set your output directory**

In `train.py`, update the `BASE_DIR` variable to point to where you want data and results stored:

```python
BASE_DIR = "Path-to-Your-Dir/DCNet-V-1.0"
```

**2. Run training**

```bash
python train.py
```

This will:
- Download MNIST automatically
- Initialize the Discrimination Layer using dataset-aware PCA
- Train the readout layer with optional review replay
- Save checkpoints and logs under `RESULT/`

---

## Training Configuration

This project exposes a small set of safe and interpretable parameters for experimentation. Other internal parameters are tightly coupled to the learning dynamics and are not recommended to modify unless you fully understand the implementation.

### Training-related Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `eval_interval` | `200` | How often to run evaluation. Smaller values give finer monitoring but may slow training. |
| `max_steps` | `None` | Maximum training steps. Useful for early stopping or quick testing. |

### Model-related Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hidden_dim` | `1000` | Neurons in the discrimination layer. Larger values increase capacity and cost. |
| `activity_optimizer` | `"inverse_matrix"` | Solver strategy: `"inverse_matrix"`, `"least_squares"`, or `"iterative"`. |
| `non_negative_strategy` | `"shift"` | Non-negativity constraint on weights: `"abs"`, `"min-max"`, `"shift"`, `"softplus"`, `"no-change"`. |

> **Stability note:** Internal parameters (e.g., learning schedules, organizing intervals, potential accumulation rules) are intentionally not exposed in this version. Modifying them may lead to unstable or undefined behavior.

---

## Reference Papers

The following papers provided theoretical grounding for this work:

- `A Local Hebbian Rule Based Neural Network Model of Invariant Object Representation and Classification.pdf`
- `Maximal dependence capturing_frcom_2022.pdf`
