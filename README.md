# SVM Obstacle Classifier

A machine-learning pipeline that classifies obstacle behaviour from positional (x, y) data using a **Support Vector Machine (SVM)**. Two features drive the classification: the **steering angle** (direction of movement) and the **Euclidean distance** (speed proxy) between consecutive obstacle positions.

---

## Obstacle Classes

| Label | Class | Description |
|---|---|---|
| `0` | **Stationary** | Obstacle barely moving — tiny jitter around a fixed position |
| `1` | **Approaching** | Obstacle moving toward the ego-vehicle (origin) |
| `2` | **Receding** | Obstacle moving away from the ego-vehicle |
| `3` | **Crossing** | Obstacle moving laterally across the ego path |

---

## Project Structure

```
MachineLearning/
├── src/                          # All source modules
│   ├── __init__.py
│   ├── constants.py              # Shared constants (class names, colours, paths)
│   ├── features.py               # Steering-angle & Euclidean-distance extraction
│   ├── data_generator.py         # Synthetic obstacle trajectory generation
│   ├── model.py                  # SVM training, evaluation, inference
│   ├── visualisation.py          # Feature-space & decision-boundary plots
│   └── main.py                   # CLI orchestration
├── tests/                        # Unit tests (pytest)
│   ├── conftest.py               # sys.path setup for test discovery
│   ├── test_constants.py
│   ├── test_features.py
│   ├── test_data_generator.py
│   └── test_model.py
├── svm_obstacle_classifier.py    # Root entry point
├── UML_Diagram.md                # UML class & module diagram
└── README.md
```

---

## Features Used by the SVM

| Feature | Formula | What it captures |
|---|---|---|
| `steering_angle` | `atan2(Δy, Δx)` in degrees | Direction of obstacle movement |
| `euclidean_distance` | `√(Δx² + Δy²)` | Speed (distance per step) |
| `distance_from_origin` | `√(x² + y²)` | How far the obstacle is from the ego-vehicle |
| `angle_to_origin` | `atan2(y, x)` in degrees | Bearing from obstacle back to ego |

---

## Installation

```bash
pip install numpy pandas scikit-learn matplotlib
```

---

## Usage

### With synthetic data (default)
```bash
python svm_obstacle_classifier.py
```

### With a real CSV file
```bash
python svm_obstacle_classifier.py --csv path/to/data.csv
```

CSV must contain at minimum `x` and `y` columns. Optional columns: `object_id`, `label`.

```
timestamp, object_id, x, y, label
0, car_01, 15.3, 2.1, 1
1, car_01, 14.1, 1.9, 1
...
```

### Tune the SVM
```bash
python svm_obstacle_classifier.py --kernel linear --C 0.5 --n-samples 60
```

| Argument | Default | Description |
|---|---|---|
| `--csv` | `None` | Path to input CSV (uses synthetic data if omitted) |
| `--kernel` | `rbf` | SVM kernel: `rbf`, `linear`, `poly`, `sigmoid` |
| `--C` | `1.0` | Regularisation strength (higher = less regularisation) |
| `--n-samples` | `40` | Synthetic obstacle tracks per class |

---

## Outputs

| File | Description |
|---|---|
| `confusion_matrix.png` | Per-class prediction accuracy heatmap |
| `feature_space.png` | Scatter plot of steering angle vs Euclidean distance, coloured by class |
| `decision_boundary.png` | SVM decision regions overlaid with training data |
| `obstacle_features.csv` | Extracted feature dataset saved for inspection |

---

## Running Tests

```bash
cd D:\MachineLearning
python -m pytest tests/ -v
```

Tests cover:

| Test file | Module | What is tested |
|---|---|---|
| `test_constants.py` | `constants.py` | Types, sizes, and exact values of all constants |
| `test_features.py` | `features.py` | Cardinal angles, 3-4-5 triangle, multi-object independence, NaN checks |
| `test_data_generator.py` | `data_generator.py` | Schema, all 4 labels, object ID prefixes, stationary variance |
| `test_model.py` | `model.py` | Pipeline structure, all kernels, probability output, ≥90% accuracy |

---

## UML Diagram

See [UML_Diagram.md](UML_Diagram.md) for the full class and module dependency diagram.

---

## How the Pipeline Works

```
Input (x, y tracks)
        │
        ▼
  extract_features()          steering_angle, euclidean_distance,
  [features.py]          →    distance_from_origin, angle_to_origin
        │
        ▼
  train_svm()                 StandardScaler → SVC (RBF kernel)
  [model.py]
        │
        ▼
  evaluate_model()            Classification report + confusion matrix
  [model.py]
        │
        ▼
  plot_feature_space()        Scatter: angle vs distance, coloured by class
  plot_decision_boundary()    SVM decision regions
  [visualisation.py]
        │
        ▼
  predict_single()            Classify a new (x_prev, y_prev) → (x_curr, y_curr) step
  [model.py]
```
