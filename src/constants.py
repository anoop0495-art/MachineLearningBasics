"""
constants.py
------------
Shared constants for the SVM obstacle classifier.
"""

RANDOM_SEED = 42

CLASS_NAMES = {
    0: "Stationary",
    1: "Approaching",
    2: "Receding",
    3: "Crossing",
}

CLASS_COLORS = {
    0: "gray",
    1: "red",
    2: "green",
    3: "blue",
}

FEATURE_COLS = [
    "steering_angle",
    "euclidean_distance",
    "distance_from_origin",
    "angle_to_origin",
]

OUTPUT_DIR = "D:/MachineLearning"
