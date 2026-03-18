"""
tests/test_constants.py
-----------------------
Unit tests for constants.py — verifies that all shared constants
have the correct types, structure, and expected values.
"""

from constants import (
    RANDOM_SEED,
    CLASS_NAMES,
    CLASS_COLORS,
    FEATURE_COLS,
    OUTPUT_DIR,
)


class TestRandomSeed:
    def test_is_integer(self):
        assert isinstance(RANDOM_SEED, int)

    def test_is_non_negative(self):
        assert RANDOM_SEED >= 0


class TestClassNames:
    def test_has_four_classes(self):
        assert len(CLASS_NAMES) == 4

    def test_keys_are_0_to_3(self):
        assert set(CLASS_NAMES.keys()) == {0, 1, 2, 3}

    def test_values_are_strings(self):
        assert all(isinstance(v, str) for v in CLASS_NAMES.values())

    def test_expected_class_names(self):
        assert CLASS_NAMES[0] == "Stationary"
        assert CLASS_NAMES[1] == "Approaching"
        assert CLASS_NAMES[2] == "Receding"
        assert CLASS_NAMES[3] == "Crossing"


class TestClassColors:
    def test_has_four_entries(self):
        assert len(CLASS_COLORS) == 4

    def test_keys_match_class_names_keys(self):
        assert set(CLASS_COLORS.keys()) == set(CLASS_NAMES.keys())

    def test_values_are_strings(self):
        assert all(isinstance(v, str) for v in CLASS_COLORS.values())

    def test_all_colors_non_empty(self):
        assert all(len(v) > 0 for v in CLASS_COLORS.values())


class TestFeatureCols:
    def test_is_list(self):
        assert isinstance(FEATURE_COLS, list)

    def test_has_four_features(self):
        assert len(FEATURE_COLS) == 4

    def test_expected_feature_names(self):
        assert "steering_angle"       in FEATURE_COLS
        assert "euclidean_distance"   in FEATURE_COLS
        assert "distance_from_origin" in FEATURE_COLS
        assert "angle_to_origin"      in FEATURE_COLS

    def test_all_strings(self):
        assert all(isinstance(f, str) for f in FEATURE_COLS)


class TestOutputDir:
    def test_is_string(self):
        assert isinstance(OUTPUT_DIR, str)

    def test_is_non_empty(self):
        assert len(OUTPUT_DIR) > 0
