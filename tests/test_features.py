"""
tests/test_features.py
----------------------
Unit tests for features.py:
    - compute_steering_angle
    - compute_euclidean_distance
    - extract_features
"""

import numpy as np
import pandas as pd
import pytest

from features import compute_steering_angle, compute_euclidean_distance, extract_features


# ---------------------------------------------------------------------------
# compute_steering_angle
# ---------------------------------------------------------------------------

class TestComputeSteeringAngle:

    def test_moving_right(self):
        """Pure rightward movement → 0°."""
        result = compute_steering_angle(
            np.array([0.0]), np.array([0.0]),
            np.array([1.0]), np.array([0.0]),
        )
        assert pytest.approx(result[0], abs=1e-6) == 0.0

    def test_moving_up(self):
        """Pure upward movement → 90°."""
        result = compute_steering_angle(
            np.array([0.0]), np.array([0.0]),
            np.array([0.0]), np.array([1.0]),
        )
        assert pytest.approx(result[0], abs=1e-6) == 90.0

    def test_moving_left(self):
        """Pure leftward movement → 180°."""
        result = compute_steering_angle(
            np.array([1.0]), np.array([0.0]),
            np.array([0.0]), np.array([0.0]),
        )
        assert pytest.approx(result[0], abs=1e-6) == 180.0

    def test_moving_down(self):
        """Pure downward movement → -90°."""
        result = compute_steering_angle(
            np.array([0.0]), np.array([1.0]),
            np.array([0.0]), np.array([0.0]),
        )
        assert pytest.approx(result[0], abs=1e-6) == -90.0

    def test_diagonal(self):
        """45° diagonal."""
        result = compute_steering_angle(
            np.array([0.0]), np.array([0.0]),
            np.array([1.0]), np.array([1.0]),
        )
        assert pytest.approx(result[0], abs=1e-6) == 45.0

    def test_range_is_within_180(self):
        """All returned angles must be in (-180, 180]."""
        rng = np.random.default_rng(0)
        x_prev = rng.uniform(-50, 50, 200)
        y_prev = rng.uniform(-50, 50, 200)
        x_curr = rng.uniform(-50, 50, 200)
        y_curr = rng.uniform(-50, 50, 200)
        angles = compute_steering_angle(x_prev, y_prev, x_curr, y_curr)
        assert np.all(angles > -180) and np.all(angles <= 180)

    def test_batch_output_shape(self):
        """Output shape matches input shape."""
        n = 50
        angles = compute_steering_angle(
            np.zeros(n), np.zeros(n), np.ones(n), np.ones(n)
        )
        assert angles.shape == (n,)


# ---------------------------------------------------------------------------
# compute_euclidean_distance
# ---------------------------------------------------------------------------

class TestComputeEuclideanDistance:

    def test_unit_step_right(self):
        result = compute_euclidean_distance(
            np.array([0.0]), np.array([0.0]),
            np.array([1.0]), np.array([0.0]),
        )
        assert pytest.approx(result[0], abs=1e-9) == 1.0

    def test_pythagoras_3_4_5(self):
        result = compute_euclidean_distance(
            np.array([0.0]), np.array([0.0]),
            np.array([3.0]), np.array([4.0]),
        )
        assert pytest.approx(result[0], abs=1e-9) == 5.0

    def test_zero_movement(self):
        """No movement → distance 0."""
        result = compute_euclidean_distance(
            np.array([5.0]), np.array([3.0]),
            np.array([5.0]), np.array([3.0]),
        )
        assert pytest.approx(result[0], abs=1e-9) == 0.0

    def test_never_negative(self):
        rng = np.random.default_rng(1)
        coords = rng.uniform(-100, 100, (4, 100))
        distances = compute_euclidean_distance(*coords)
        assert np.all(distances >= 0)

    def test_symmetry(self):
        """Distance from A→B equals B→A."""
        d_fwd = compute_euclidean_distance(
            np.array([1.0]), np.array([2.0]),
            np.array([4.0]), np.array([6.0]),
        )
        d_bwd = compute_euclidean_distance(
            np.array([4.0]), np.array([6.0]),
            np.array([1.0]), np.array([2.0]),
        )
        assert pytest.approx(d_fwd[0], abs=1e-9) == d_bwd[0]


# ---------------------------------------------------------------------------
# extract_features
# ---------------------------------------------------------------------------

class TestExtractFeatures:

    def _simple_df(self):
        """Three-step track for a single object."""
        return pd.DataFrame({
            "object_id": ["A", "A", "A"],
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 0.0, 0.0],
        })

    def test_output_columns_present(self):
        df = extract_features(self._simple_df())
        for col in ["steering_angle", "euclidean_distance",
                    "distance_from_origin", "angle_to_origin"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_first_row_dropped_per_object(self):
        """N rows per object → N-1 feature rows (no previous point for first)."""
        df = extract_features(self._simple_df())
        assert len(df) == 2  # 3 rows - 1

    def test_correct_steering_angle_rightward(self):
        """Moving purely in +X → steering angle 0°."""
        df = extract_features(self._simple_df())
        assert pytest.approx(df["steering_angle"].iloc[0], abs=1e-6) == 0.0

    def test_correct_euclidean_distance(self):
        """Each step is 1 unit in X → distance = 1.0."""
        df = extract_features(self._simple_df())
        assert pytest.approx(df["euclidean_distance"].iloc[0], abs=1e-6) == 1.0

    def test_distance_from_origin(self):
        """At (1,0) distance from origin = 1.0."""
        df = extract_features(self._simple_df())
        assert pytest.approx(df["distance_from_origin"].iloc[0], abs=1e-6) == 1.0

    def test_multi_object_independence(self):
        """First row of each object is dropped independently."""
        data = pd.DataFrame({
            "object_id": ["A", "A", "B", "B", "B"],
            "x":         [0.0, 1.0, 0.0, 1.0, 2.0],
            "y":         [0.0, 0.0, 5.0, 5.0, 5.0],
        })
        df = extract_features(data)
        # Object A contributes 1 row, object B contributes 2 rows
        assert len(df) == 3

    def test_no_object_id_column(self):
        """Works with a DataFrame that has no object_id column."""
        df_no_id = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0]})
        df = extract_features(df_no_id)
        assert len(df) == 2

    def test_no_nan_in_output(self):
        df = extract_features(self._simple_df())
        assert not df[["steering_angle", "euclidean_distance",
                        "distance_from_origin", "angle_to_origin"]].isnull().any().any()
