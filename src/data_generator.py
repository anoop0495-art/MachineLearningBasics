"""
data_generator.py
-----------------
Synthetic obstacle trajectory data generation for the SVM classifier.

Each generator produces labelled (x, y) tracks:
    0 - Stationary : jitter around a fixed position
    1 - Approaching: moving toward the ego-vehicle at origin
    2 - Receding   : moving away from the ego-vehicle
    3 - Crossing   : moving laterally across the ego path

Public API
----------
    generate_synthetic_data(n_per_class) -> pd.DataFrame
"""

import numpy as np
import pandas as pd

from constants import RANDOM_SEED

np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _make_stationary(n: int) -> pd.DataFrame:
    x0, y0 = np.random.uniform(5, 30, (2, n))
    records = []
    for i in range(n):
        steps = np.random.randint(5, 15)
        for _ in range(steps):
            records.append({
                "object_id": f"S{i}",
                "x": x0[i] + np.random.normal(0, 0.1),
                "y": y0[i] + np.random.normal(0, 0.1),
                "label": 0,
            })
    return pd.DataFrame(records)


def _make_approaching(n: int) -> pd.DataFrame:
    records = []
    for i in range(n):
        dist0 = np.random.uniform(15, 40)
        angle = np.random.uniform(-np.pi / 3, np.pi / 3)
        x0 = dist0 * np.cos(angle) + np.random.normal(0, 0.5)
        y0 = dist0 * np.sin(angle) + np.random.normal(0, 0.5)
        steps = np.random.randint(8, 20)
        speed = np.random.uniform(0.5, 2.0)
        for _ in range(steps):
            norm = np.sqrt(x0 ** 2 + y0 ** 2) + 1e-9
            x0 -= speed * (x0 / norm) + np.random.normal(0, 0.05)
            y0 -= speed * (y0 / norm) + np.random.normal(0, 0.05)
            records.append({"object_id": f"A{i}", "x": x0, "y": y0, "label": 1})
    return pd.DataFrame(records)


def _make_receding(n: int) -> pd.DataFrame:
    records = []
    for i in range(n):
        dist0 = np.random.uniform(2, 15)
        angle = np.random.uniform(-np.pi, np.pi)
        x0 = dist0 * np.cos(angle)
        y0 = dist0 * np.sin(angle)
        steps = np.random.randint(8, 20)
        speed = np.random.uniform(0.5, 2.0)
        for _ in range(steps):
            norm = np.sqrt(x0 ** 2 + y0 ** 2) + 1e-9
            x0 += speed * (x0 / norm) + np.random.normal(0, 0.05)
            y0 += speed * (y0 / norm) + np.random.normal(0, 0.05)
            records.append({"object_id": f"R{i}", "x": x0, "y": y0, "label": 2})
    return pd.DataFrame(records)


def _make_crossing(n: int) -> pd.DataFrame:
    records = []
    for i in range(n):
        y0 = np.random.uniform(-5, 5)
        x0 = np.random.uniform(-30, 0)
        dir_x = np.random.choice([-1, 1])
        speed = np.random.uniform(0.5, 2.5)
        steps = np.random.randint(8, 20)
        for _ in range(steps):
            x0 += dir_x * speed + np.random.normal(0, 0.05)
            y0 += np.random.normal(0, 0.1)
            records.append({"object_id": f"C{i}", "x": x0, "y": y0, "label": 3})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_synthetic_data(n_per_class: int = 40) -> pd.DataFrame:
    """
    Return a labelled DataFrame of synthetic obstacle trajectories.

    Parameters
    ----------
    n_per_class : int
        Number of individual obstacle tracks per class (default 40).

    Returns
    -------
    pd.DataFrame with columns: timestamp, object_id, x, y, label
    """
    frames = [
        _make_stationary(n_per_class),
        _make_approaching(n_per_class),
        _make_receding(n_per_class),
        _make_crossing(n_per_class),
    ]
    df = pd.concat(frames, ignore_index=True)
    df.reset_index(inplace=True)
    df.rename(columns={"index": "timestamp"}, inplace=True)
    return df
