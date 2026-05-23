"""
Decision tree from scratch.

Part 1 implements a one-level decision tree ("stump") on a categorical feature,
choosing the split that minimizes the weighted Gini index.
Part 2 trains a depth-limited scikit-learn DecisionTreeClassifier on numeric
features and reports train/test accuracy.

Uses the public Breast Cancer Wisconsin dataset bundled with scikit-learn, so
no external data files are needed.

Run:
    python decision_tree.py
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


def gini_index(y_left, y_right):
    """Weighted Gini impurity of a binary split."""
    y_left = np.asarray(y_left)
    y_right = np.asarray(y_right)
    n = len(y_left) + len(y_right)

    def impurity(y):
        if len(y) == 0:
            return 0.0
        p = np.mean(y)
        return 2 * p * (1 - p)

    return (len(y_left) / n) * impurity(y_left) + (len(y_right) / n) * impurity(y_right)


def fit_stump(x, y):
    """Find the single-threshold split on numeric feature x minimizing Gini."""
    x = np.asarray(x)
    y = np.asarray(y)
    best = None
    for thr in np.unique(x):
        left_mask = x <= thr
        gini = gini_index(y[left_mask], y[~left_mask])
        if best is None or gini < best["gini"]:
            best = {
                "threshold": thr,
                "gini": gini,
                "left_prediction": int(round(np.mean(y[left_mask]))) if left_mask.any() else 0,
                "right_prediction": int(round(np.mean(y[~left_mask]))) if (~left_mask).any() else 0,
            }
    return best


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    # ---- Part 1: stump on a single feature ('mean radius', column 0) ----
    feature_idx = 0
    stump = fit_stump(X[:, feature_idx], y)
    print("Decision stump on feature:", data.feature_names[feature_idx])
    print(f"  split at {stump['threshold']:.2f}  (Gini = {stump['gini']:.4f})")
    print(f"  <= threshold -> class {stump['left_prediction']}")
    print(f"  >  threshold -> class {stump['right_prediction']}")

    # ---- Part 2: full tree via scikit-learn ----
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_tr, y_tr)
    print("\nDecisionTreeClassifier (max_depth=3):")
    print(f"  train accuracy = {accuracy_score(y_tr, model.predict(X_tr)):.3f}")
    print(f"  test  accuracy = {accuracy_score(y_te, model.predict(X_te)):.3f}")


if __name__ == "__main__":
    main()
