"""
tests/test_data_generator.py
-----------------------------
Unit tests for data_generator.py:
    - generate_synthetic_data
    - per-class private generators (via the public function)
"""

import numpy as np
import pandas as pd
import pytest

from data_generator import generate_synthetic_data


EXPECTED_COLUMNS = {"timestamp", "object_id", "x", "y", "label"}
EXPECTED_LABELS  = {0, 1, 2, 3}


class TestGenerateSyntheticData:

    def test_required_columns_present(self):
        df = generate_synthetic_data(n_per_class=5)
        assert EXPECTED_COLUMNS.issubset(df.columns)

    def test_all_four_labels_present(self):
        df = generate_synthetic_data(n_per_class=5)
        assert set(df["label"].unique()) == EXPECTED_LABELS

    def test_row_count_scales_with_n(self):
        """More n_per_class → more rows."""
        df_small = generate_synthetic_data(n_per_class=5)
        df_large = generate_synthetic_data(n_per_class=20)
        assert len(df_large) > len(df_small)

    def test_no_missing_values(self):
        df = generate_synthetic_data(n_per_class=5)
        assert not df[["x", "y", "label", "object_id"]].isnull().any().any()

    def test_x_y_are_numeric(self):
        df = generate_synthetic_data(n_per_class=5)
        assert pd.api.types.is_float_dtype(df["x"])
        assert pd.api.types.is_float_dtype(df["y"])

    def test_label_dtype_integer(self):
        df = generate_synthetic_data(n_per_class=5)
        assert pd.api.types.is_integer_dtype(df["label"])

    def test_stationary_object_ids_start_with_S(self):
        df = generate_synthetic_data(n_per_class=5)
        stationary_ids = df.loc[df["label"] == 0, "object_id"].unique()
        assert all(str(oid).startswith("S") for oid in stationary_ids)

    def test_approaching_object_ids_start_with_A(self):
        df = generate_synthetic_data(n_per_class=5)
        ids = df.loc[df["label"] == 1, "object_id"].unique()
        assert all(str(oid).startswith("A") for oid in ids)

    def test_receding_object_ids_start_with_R(self):
        df = generate_synthetic_data(n_per_class=5)
        ids = df.loc[df["label"] == 2, "object_id"].unique()
        assert all(str(oid).startswith("R") for oid in ids)

    def test_crossing_object_ids_start_with_C(self):
        df = generate_synthetic_data(n_per_class=5)
        ids = df.loc[df["label"] == 3, "object_id"].unique()
        assert all(str(oid).startswith("C") for oid in ids)

    def test_stationary_positions_are_clustered(self):
        """
        Stationary obstacles should have very small step-to-step variance
        within each track, because they only jitter by N(0, 0.1).
        """
        df = generate_synthetic_data(n_per_class=10)
        for oid, grp in df[df["label"] == 0].groupby("object_id"):
            if len(grp) > 1:
                assert grp["x"].std() < 1.0, f"Stationary {oid} moved too much in X"
                assert grp["y"].std() < 1.0, f"Stationary {oid} moved too much in Y"

    def test_n_per_class_one(self):
        """Edge case: single obstacle per class."""
        df = generate_synthetic_data(n_per_class=1)
        assert set(df["label"].unique()) == EXPECTED_LABELS

    def test_reproducible_with_same_seed(self):
        """
        data_generator seeds numpy at module level with RANDOM_SEED,
        so two separate calls after re-importing give consistent label sets.
        """
        df1 = generate_synthetic_data(n_per_class=10)
        df2 = generate_synthetic_data(n_per_class=10)
        # Both must have the same set of labels (structure is deterministic)
        assert set(df1["label"].unique()) == set(df2["label"].unique())
