# ML Algorithms from Scratch

Implementations of core machine-learning algorithms I built while studying data
science and machine learning. Each algorithm is written from first principles in
Python/NumPy (and JAX for the neural network) rather than called from a library,
then validated against the equivalent scikit-learn implementation where one
exists. Every script is self-contained and runs on public datasets — no external
data files needed.

## Contents

| File | What it does |
|------|--------------|
| `linear_regression.py` | Simple linear regression via the closed-form least-squares solution, with R² evaluation, a residual plot, and validation against scikit-learn. |
| `decision_tree.py` | A decision-tree "stump" that selects the split minimizing the weighted Gini index, plus a depth-limited scikit-learn tree with train/test accuracy (Breast Cancer dataset). |
| `kmeans.py` | k-means clustering (Lloyd's algorithm) from scratch, applied to the 8×8 handwritten-digits dataset; recovers digit-like cluster centers and uses an elbow plot to choose k. |
| `neural_net_jax.py` | A two-layer ReLU neural network built from scratch in JAX (forward pass, loss, autodiff, gradient-descent loop). Demonstrated on nonlinear regression and on digit classification (~95%+ test accuracy). |
| `nlp_sentiment.py` | An end-to-end NLP sentiment pipeline: text preprocessing (regex, tokenization, stop-word removal) → Bag-of-Words features → logistic-regression classifier → confusion-matrix evaluation. |

## Tech

Python, NumPy, scikit-learn, matplotlib, JAX.

## Running

```bash
pip install numpy scikit-learn matplotlib
python linear_regression.py
python decision_tree.py
python kmeans.py
python nlp_sentiment.py

# the neural network additionally needs JAX:
pip install jax jaxlib
python neural_net_jax.py
```

## Notes

These are clean re-implementations written to demonstrate understanding of the
underlying algorithms. The neural-network code uses JAX's automatic
differentiation for gradients but implements the network, loss, and training
loop directly.
