"""
features.py
-----------
Feature engineering for the SVM obstacle classifier.

Functions
---------
compute_steering_angle   : bearing angle of movement vector (degrees)
compute_euclidean_distance: Euclidean distance between consecutive positions
extract_features         : build the full feature DataFrame from raw (x, y) data
"""

import numpy as np
import pandas as pd


def compute_steering_angle(
    x_prev: np.ndarray, y_prev: np.ndarray,
    x_curr: np.ndarray, y_curr: np.ndarray,
) -> np.ndarray:
    """
    Bearing (steering) angle of the obstacle's movement vector in degrees.
    Measured from the positive X-axis; range (-180, 180].
    """
    dx = x_curr - x_prev
    dy = y_curr - y_prev
    return np.degrees(np.arctan2(dy, dx))


def compute_euclidean_distance(
    x_prev: np.ndarray, y_prev: np.ndarray,
    x_curr: np.ndarray, y_curr: np.ndarray,
) -> np.ndarray:
    """Euclidean distance traveled between two consecutive positions."""
    return np.sqrt((x_curr - x_prev) ** 2 + (y_curr - y_prev) ** 2)


def extract_features(
    df: pd.DataFrame,
    x_col: str = "x",
    y_col: str = "y",
    id_col: str = "object_id",
) -> pd.DataFrame:
    """
    Compute per-step features for every obstacle track.

    Input DataFrame must have at minimum columns [x, y].
    An 'object_id' column is expected for multi-object data; if absent a
    single-object assumption (id=0) is applied.

    Returns a new DataFrame (first row per object dropped — no prior point).
    Added columns:
        steering_angle       : degrees
        euclidean_distance   : metres (or same unit as x/y)
        distance_from_origin : radial distance from ego (0,0)
        angle_to_origin      : bearing to ego in degrees
    """
    if id_col not in df.columns:
        df = df.copy()
        df[id_col] = 0

    df = df.sort_values([id_col]).copy()

    grp = df.groupby(id_col)
    df["x_prev"] = grp[x_col].shift(1)
    df["y_prev"] = grp[y_col].shift(1)

    df.dropna(subset=["x_prev", "y_prev"], inplace=True)

    df["steering_angle"] = compute_steering_angle(
        df["x_prev"].values, df["y_prev"].values,
        df[x_col].values, df[y_col].values,
    )
    df["euclidean_distance"] = compute_euclidean_distance(
        df["x_prev"].values, df["y_prev"].values,
        df[x_col].values, df[y_col].values,
    )
    df["distance_from_origin"] = np.sqrt(df[x_col] ** 2 + df[y_col] ** 2)
    df["angle_to_origin"] = np.degrees(np.arctan2(df[y_col], df[x_col]))

    return df.reset_index(drop=True)
