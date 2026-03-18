"""
main.py
-------
Entry point for the SVM obstacle classifier pipeline.

Usage
-----
    # Synthetic data (default)
    python main.py

    # Real CSV with columns: object_id, x, y, label
    python main.py --csv path/to/data.csv

    # Tune kernel and regularisation
    python main.py --kernel linear --C 0.5 --n-samples 60

CSV format expected:
    timestamp, object_id, x, y, label
    ('label' is optional — feature extraction only if absent)
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from constants import CLASS_NAMES, FEATURE_COLS, RANDOM_SEED, OUTPUT_DIR
from data_generator import generate_synthetic_data
from features import extract_features
from model import train_svm, evaluate_model, predict_single
from visualisation import plot_feature_space, plot_decision_boundary

np.random.seed(RANDOM_SEED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SVM Obstacle Classifier")
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path to CSV with columns: object_id, x, y[, label]",
    )
    parser.add_argument(
        "--kernel", type=str, default="rbf",
        choices=["rbf", "linear", "poly", "sigmoid"],
        help="SVM kernel (default: rbf)",
    )
    parser.add_argument(
        "--C", type=float, default=1.0,
        help="SVM regularisation parameter (default: 1.0)",
    )
    parser.add_argument(
        "--n-samples", type=int, default=40,
        help="Synthetic obstacles per class (default: 40)",
    )
    return parser.parse_args()


def load_data(args: argparse.Namespace) -> pd.DataFrame:
    if args.csv:
        print(f"Loading data from: {args.csv}")
        raw = pd.read_csv(args.csv)
        required = {"x", "y"}
        if not required.issubset(raw.columns):
            raise ValueError(f"CSV must contain columns: {required}")
        if "label" not in raw.columns:
            print("WARNING: No 'label' column — feature extraction only.")
    else:
        print("No CSV provided — generating synthetic obstacle data...")
        raw = generate_synthetic_data(n_per_class=args.n_samples)
        print(f"Generated {len(raw)} observations across {len(CLASS_NAMES)} classes.\n")
    return raw


def main() -> None:
    args = parse_args()

    # 1. Data
    raw = load_data(args)

    # 2. Feature extraction
    df_feat = extract_features(raw, x_col="x", y_col="y")
    print("Sample features:")
    cols_to_show = FEATURE_COLS + (["label"] if "label" in df_feat.columns else [])
    print(df_feat[cols_to_show].head(10).to_string(index=False))

    has_labels = "label" in df_feat.columns

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not has_labels:
        out_path = os.path.join(OUTPUT_DIR, "obstacle_features.csv")
        df_feat[FEATURE_COLS + ["x", "y"]].to_csv(out_path, index=False)
        print(f"\nFeature dataset saved → {out_path}")
        return

    # 3. Train / evaluate
    X = df_feat[FEATURE_COLS].values
    y = df_feat["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y,
    )
    print(f"\nTraining SVM (kernel={args.kernel}, C={args.C}) ...")
    print(f"  Train: {len(X_train)}   Test: {len(X_test)}")

    model = train_svm(X_train, y_train, kernel=args.kernel, C=args.C)
    evaluate_model(model, X_test, y_test)

    # 4. Visualisations
    plot_feature_space(df_feat)
    plot_decision_boundary(model, df_feat)

    # 5. Example inference
    print("\n--- Example single-step predictions ---")
    predict_single(model, x_prev=20,   y_prev=5,  x_curr=18,    y_curr=4)     # approaching
    predict_single(model, x_prev=5,    y_prev=5,  x_curr=7,     y_curr=6)     # receding
    predict_single(model, x_prev=-10,  y_prev=2,  x_curr=-8,    y_curr=2)     # crossing
    predict_single(model, x_prev=15,   y_prev=3,  x_curr=15.05, y_curr=3.05)  # stationary

    # 6. Save feature CSV
    out_path = os.path.join(OUTPUT_DIR, "obstacle_features.csv")
    df_feat[FEATURE_COLS + ["label", "x", "y"]].to_csv(out_path, index=False)
    print(f"\nFeature dataset saved → {out_path}")


if __name__ == "__main__":
    main()
