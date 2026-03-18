"""
tests/test_model.py
-------------------
Unit tests for model.py:
    - train_svm
    - predict_single
    - evaluate_model (smoke test — output side-effects mocked)
"""

import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from sklearn.pipeline import Pipeline

from model import train_svm, predict_single, evaluate_model
from constants import CLASS_NAMES


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _make_data(n_per_class: int = 30, n_features: int = 4, seed: int = 0):
    """Linearly separable toy dataset with 4 classes."""
    rng = np.random.default_rng(seed)
    classes = list(CLASS_NAMES.keys())
    X_parts, y_parts = [], []
    for i, cls in enumerate(classes):
        center = np.array([i * 20.0, i * 5.0, i * 3.0, i * 10.0])
        X_parts.append(rng.normal(loc=center, scale=0.5, size=(n_per_class, n_features)))
        y_parts.append(np.full(n_per_class, cls))
    return np.vstack(X_parts), np.concatenate(y_parts)


@pytest.fixture
def trained_model():
    X, y = _make_data()
    return train_svm(X, y, kernel="rbf", C=1.0)


# ---------------------------------------------------------------------------
# train_svm
# ---------------------------------------------------------------------------

class TestTrainSvm:

    def test_returns_pipeline(self):
        X, y = _make_data()
        model = train_svm(X, y)
        assert isinstance(model, Pipeline)

    def test_pipeline_has_scaler_and_svm(self):
        X, y = _make_data()
        model = train_svm(X, y)
        step_names = [name for name, _ in model.steps]
        assert "scaler" in step_names
        assert "svm" in step_names

    def test_predict_returns_correct_shape(self, trained_model):
        X, _ = _make_data(n_per_class=10)
        preds = trained_model.predict(X)
        assert preds.shape == (len(X),)

    def test_predict_only_known_classes(self, trained_model):
        X, _ = _make_data(n_per_class=10)
        preds = trained_model.predict(X)
        assert set(preds).issubset(set(CLASS_NAMES.keys()))

    def test_probability_output_sums_to_one(self, trained_model):
        X, _ = _make_data(n_per_class=5)
        proba = trained_model.predict_proba(X)
        assert proba.shape[1] == len(CLASS_NAMES)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_different_kernels_accepted(self):
        X, y = _make_data()
        for kernel in ["rbf", "linear", "poly", "sigmoid"]:
            model = train_svm(X, y, kernel=kernel)
            assert isinstance(model, Pipeline)

    def test_high_accuracy_on_separable_data(self, trained_model):
        """Linearly separable toy data should achieve near-perfect accuracy."""
        X, y = _make_data()
        preds = trained_model.predict(X)
        accuracy = (preds == y).mean()
        assert accuracy >= 0.90, f"Expected ≥90% accuracy, got {accuracy:.1%}"


# ---------------------------------------------------------------------------
# predict_single
# ---------------------------------------------------------------------------

class TestPredictSingle:

    def test_returns_string(self, trained_model):
        result = predict_single(trained_model, 0, 0, 1, 0)
        assert isinstance(result, str)

    def test_returns_known_class_name(self, trained_model):
        result = predict_single(trained_model, 0, 0, 1, 0)
        assert result in CLASS_NAMES.values()

    def test_zero_movement_does_not_crash(self, trained_model):
        """Zero-length movement vector (stationary) must not raise."""
        result = predict_single(trained_model, 5.0, 5.0, 5.0, 5.0)
        assert result in CLASS_NAMES.values()

    def test_large_displacement_does_not_crash(self, trained_model):
        result = predict_single(trained_model, 0, 0, 1000, 1000)
        assert result in CLASS_NAMES.values()

    def test_negative_coordinates_accepted(self, trained_model):
        result = predict_single(trained_model, -10, -10, -9, -9)
        assert result in CLASS_NAMES.values()


# ---------------------------------------------------------------------------
# evaluate_model (smoke test — no file I/O, no display)
# ---------------------------------------------------------------------------

class TestEvaluateModel:

    @patch("model.plt.show")
    @patch("model.plt.savefig")
    def test_runs_without_error(self, mock_save, mock_show, trained_model, capsys):
        X, y = _make_data(n_per_class=10)
        evaluate_model(trained_model, X, y)
        captured = capsys.readouterr()
        assert "Classification Report" in captured.out

    @patch("model.plt.show")
    @patch("model.plt.savefig")
    def test_prints_f1_score(self, mock_save, mock_show, trained_model, capsys):
        X, y = _make_data(n_per_class=10)
        evaluate_model(trained_model, X, y)
        captured = capsys.readouterr()
        assert "F1-macro" in captured.out

    @patch("model.plt.show")
    @patch("model.plt.savefig")
    def test_savefig_called(self, mock_save, mock_show, trained_model):
        X, y = _make_data(n_per_class=10)
        evaluate_model(trained_model, X, y)
        mock_save.assert_called_once()
