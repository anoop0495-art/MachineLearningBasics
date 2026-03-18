"""
visualisation.py
----------------
Plotting utilities for the SVM obstacle classifier.

Public API
----------
    plot_feature_space(df_feat, label_col)
    plot_decision_boundary(model, df_feat, label_col)
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from sklearn.pipeline import Pipeline

from constants import CLASS_NAMES, CLASS_COLORS, OUTPUT_DIR


def plot_feature_space(df_feat: pd.DataFrame, label_col: str = "label") -> None:
    """
    Scatter plot of steering_angle vs euclidean_distance coloured by class.

    Parameters
    ----------
    df_feat   : DataFrame with columns steering_angle, euclidean_distance, <label_col>
    label_col : Column name containing integer class labels
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    for lbl, name in CLASS_NAMES.items():
        mask = df_feat[label_col] == lbl
        ax.scatter(
            df_feat.loc[mask, "steering_angle"],
            df_feat.loc[mask, "euclidean_distance"],
            label=name, color=CLASS_COLORS[lbl], alpha=0.6, s=30,
        )

    ax.set_xlabel("Steering Angle (°)")
    ax.set_ylabel("Euclidean Distance (m)")
    ax.set_title("Feature Space — Obstacle Trajectories")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "feature_space.png")
    plt.savefig(out_path, dpi=150)
    print(f"Feature space plot saved → {out_path}")
    plt.show()


def plot_decision_boundary(
    model: Pipeline,
    df_feat: pd.DataFrame,
    label_col: str = "label",
) -> None:
    """
    Filled contour plot of the SVM decision boundary in the
    (steering_angle, euclidean_distance) subspace. Auxiliary features are
    held at their median values to produce the 2-D slice.

    Parameters
    ----------
    model     : Fitted sklearn Pipeline from model.train_svm
    df_feat   : DataFrame with all four feature columns plus <label_col>
    label_col : Column name containing integer class labels
    """
    x_min = df_feat["steering_angle"].min() - 10
    x_max = df_feat["steering_angle"].max() + 10
    y_min = df_feat["euclidean_distance"].min() - 0.5
    y_max = df_feat["euclidean_distance"].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 400),
        np.linspace(y_min, y_max, 400),
    )

    med_dist_origin = df_feat["distance_from_origin"].median()
    med_angle_origin = df_feat["angle_to_origin"].median()

    grid = np.c_[
        xx.ravel(), yy.ravel(),
        np.full(xx.size, med_dist_origin),
        np.full(xx.size, med_angle_origin),
    ]
    Z = model.predict(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(10, 7))
    cmap = plt.cm.get_cmap("Pastel1", len(CLASS_NAMES))
    ax.contourf(xx, yy, Z, alpha=0.35, cmap=cmap)

    for lbl, name in CLASS_NAMES.items():
        mask = df_feat[label_col] == lbl
        ax.scatter(
            df_feat.loc[mask, "steering_angle"],
            df_feat.loc[mask, "euclidean_distance"],
            label=name, color=CLASS_COLORS[lbl],
            edgecolors="k", linewidths=0.4, s=30, alpha=0.8,
        )

    patches = [mpatches.Patch(color=CLASS_COLORS[l], label=n)
               for l, n in CLASS_NAMES.items()]
    ax.legend(handles=patches, loc="upper right")
    ax.set_xlabel("Steering Angle (°)")
    ax.set_ylabel("Euclidean Distance (m)")
    ax.set_title("SVM Decision Boundary\n(Steering Angle vs Euclidean Distance)")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "decision_boundary.png")
    plt.savefig(out_path, dpi=150)
    print(f"Decision boundary saved → {out_path}")
    plt.show()
