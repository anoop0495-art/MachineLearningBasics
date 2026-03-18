# SVM Obstacle Classifier — UML Module Diagram

## Class & Module Diagram

```mermaid
classDiagram
    direction TB

    class constants {
        <<module>>
        +int RANDOM_SEED
        +dict CLASS_NAMES
        +dict CLASS_COLORS
        +list FEATURE_COLS
        +str OUTPUT_DIR
    }

    class features {
        <<module>>
        +compute_steering_angle(x_prev, y_prev, x_curr, y_curr) ndarray
        +compute_euclidean_distance(x_prev, y_prev, x_curr, y_curr) ndarray
        +extract_features(df, x_col, y_col, id_col) DataFrame
    }

    class data_generator {
        <<module>>
        -_make_stationary(n) DataFrame
        -_make_approaching(n) DataFrame
        -_make_receding(n) DataFrame
        -_make_crossing(n) DataFrame
        +generate_synthetic_data(n_per_class) DataFrame
    }

    class model {
        <<module>>
        +train_svm(X_train, y_train, kernel, C, gamma) Pipeline
        +evaluate_model(model, X_test, y_test) void
        +predict_single(model, x_prev, y_prev, x_curr, y_curr) str
    }

    class visualisation {
        <<module>>
        +plot_feature_space(df_feat, label_col) void
        +plot_decision_boundary(model, df_feat, label_col) void
    }

    class main {
        <<module>>
        +parse_args() Namespace
        +load_data(args) DataFrame
        +main() void
    }

    class svm_obstacle_classifier {
        <<entry point>>
        +main()
    }

    class SVMPipeline {
        <<sklearn Pipeline>>
        +StandardScaler scaler
        +SVC svm
        +fit(X, y) Pipeline
        +predict(X) ndarray
        +predict_proba(X) ndarray
    }

    class ObstacleClass {
        <<enumeration>>
        0 Stationary
        1 Approaching
        2 Receding
        3 Crossing
    }

    features        ..> constants       : imports RANDOM_SEED
    data_generator  ..> constants       : imports RANDOM_SEED
    model           ..> constants       : imports CLASS_NAMES, RANDOM_SEED, OUTPUT_DIR
    visualisation   ..> constants       : imports CLASS_NAMES, CLASS_COLORS, OUTPUT_DIR
    main            ..> constants       : imports CLASS_NAMES, FEATURE_COLS, RANDOM_SEED, OUTPUT_DIR
    model           ..> features        : uses compute_steering_angle, compute_euclidean_distance
    main            ..> features        : calls extract_features()
    main            ..> data_generator  : calls generate_synthetic_data()
    main            ..> model           : calls train_svm, evaluate_model, predict_single
    main            ..> visualisation   : calls plot_feature_space, plot_decision_boundary
    svm_obstacle_classifier ..> main    : imports and calls main()
    model           ..> SVMPipeline     : creates and returns
    data_generator  ..> ObstacleClass   : labels rows with
    model           ..> ObstacleClass   : predicts
```

---

## Module Descriptions

| Module | Role |
|---|---|
| `constants.py` | Shared configuration — class names, colours, feature column list, output path |
| `features.py` | Computes steering angle, Euclidean distance, and full feature DataFrame from raw (x, y) tracks |
| `data_generator.py` | Generates synthetic labelled obstacle trajectories for training and testing |
| `model.py` | Builds and fits the SVM pipeline, evaluates performance, and performs single-step inference |
| `visualisation.py` | Produces the feature-space scatter plot and the SVM decision boundary plot |
| `main.py` | CLI entry point — orchestrates the full pipeline from data loading to inference |
| `svm_obstacle_classifier.py` | Thin backwards-compatible shim that delegates to `main.py` |

---

## Obstacle Classes

| Label | Class | Description |
|---|---|---|
| `0` | **Stationary** | Obstacle barely moving — tiny jitter around a fixed position |
| `1` | **Approaching** | Obstacle moving toward the ego-vehicle (origin) |
| `2` | **Receding** | Obstacle moving away from the ego-vehicle |
| `3` | **Crossing** | Obstacle moving laterally across the ego path |

---

## Features Used by the SVM

| Feature | Description |
|---|---|
| `steering_angle` | Bearing of the movement vector in degrees — `atan2(Δy, Δx)` |
| `euclidean_distance` | Distance traveled between two consecutive positions |
| `distance_from_origin` | Radial distance of the obstacle from the ego-vehicle `(0, 0)` |
| `angle_to_origin` | Bearing from the obstacle back to the ego-vehicle |

---

## Dependency Flow

```
svm_obstacle_classifier.py
        │
        ▼
     main.py  ──────────────────────────────────────────┐
        │                                               │
        ├──► data_generator.py ──► constants.py         │
        │                                               │
        ├──► features.py       ──► constants.py         │
        │                                               │
        ├──► model.py          ──► constants.py         │
        │         │            ──► features.py          │
        │         └──────────────► SVMPipeline          │
        │                                               │
        └──► visualisation.py  ──► constants.py ────────┘
```

> **Dashed arrows (`..>`)** in the class diagram denote import/dependency relationships.  
> `constants` is the shared foundation — every module depends on it.  
> `main` is the orchestrator — it wires all modules together but nothing depends on it.
