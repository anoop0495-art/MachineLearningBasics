"""
svm_obstacle_classifier.py
--------------------------
Root-level entry point. Adds src/ to the path and delegates to src/main.py.

Run the classifier with:
    python svm_obstacle_classifier.py [--csv <file>] [--kernel rbf] [--C 1.0] [--n-samples 40]
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from main import main  # noqa: E402

if __name__ == "__main__":
    main()
