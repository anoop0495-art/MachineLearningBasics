"""
model.py
--------
SVM model training, evaluation, and single-step inference.

Public API
----------
    train_svm(X_train, y_train, kernel, C, gamma) -> Pipeline
    evaluate_model(model, X_test, y_test)
    predict_single(model, x_prev, y_prev, x_curr, y_curr) -> str
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

from constants import CLASS_NAMES, RANDOM_SEED, OUTPUT_DIR
from features import compute_steering_angle, compute_euclidean_distance


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str = "scale",
) -> Pipeline:
    """
    Build and fit a StandardScaler → SVC pipeline.

    Parameters
    ----------
    X_train : array of shape (n_samples, n_features)
    y_train : array of shape (n_samples,)
    kernel  : SVM kernel type ('rbf', 'linear', 'poly', 'sigmoid')
    C       : regularisation parameter
    gamma   : kernel coefficient ('scale' or 'auto' or float)

    Returns
    -------
    Fitted sklearn Pipeline
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel=kernel, C=C, gamma=gamma,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            probability=True,
        )),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(model: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> None:
    """
    Print a classification report and save the confusion matrix.

    Parameters
    ----------
    model  : Fitted pipeline returned by train_svm
    X_test : Feature matrix for the test split
    y_test : True labels for the test split
    """
    y_pred = model.predict(X_test)

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=list(CLASS_NAMES.values())))

    cv_scores = cross_val_score(model, X_test, y_test, cv=5, scoring="f1_macro")
    print(f"5-fold CV F1-macro: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=list(CLASS_NAMES.values()))
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("SVM Obstacle Classifier — Confusion Matrix")
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=150)
    print(f"Confusion matrix saved → {out_path}")
    plt.show()


def predict_single(
    model: Pipeline,
    x_prev: float, y_prev: float,
    x_curr: float, y_curr: float,
) -> str:
    """
    Classify a single obstacle step given two consecutive (x, y) positions.

    Parameters
    ----------
    model          : Fitted pipeline returned by train_svm
    x_prev, y_prev : Previous obstacle position
    x_curr, y_curr : Current obstacle position

    Returns
    -------
    Class label string (e.g. 'Approaching')
    """
    sa = compute_steering_angle(
        np.array([x_prev]), np.array([y_prev]),
        np.array([x_curr]), np.array([y_curr]),
    )
    ed = compute_euclidean_distance(
        np.array([x_prev]), np.array([y_prev]),
        np.array([x_curr]), np.array([y_curr]),
    )
    dist_origin = np.sqrt(x_curr ** 2 + y_curr ** 2)
    ang_origin = np.degrees(np.arctan2(y_curr, x_curr))

    feat = np.array([[sa[0], ed[0], dist_origin, ang_origin]])
    pred = model.predict(feat)[0]
    prob = model.predict_proba(feat)[0]
    label = CLASS_NAMES[pred]

    print(f"\nPrediction: {label}  (confidence: {prob[pred]:.1%})")
    print(f"  steering_angle={sa[0]:.2f}°  euclidean_dist={ed[0]:.3f}m")
    return label
