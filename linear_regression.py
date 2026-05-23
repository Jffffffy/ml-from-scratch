"""
Simple linear regression implemented from scratch.

Fits y = a*x + b using the closed-form least-squares solution, then evaluates
the fit with the coefficient of determination (R^2) and a residual plot.
The from-scratch result is validated against scikit-learn's LinearRegression.

Run:
    python linear_regression.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


def regression_parameters(x, y):
    """Return [a, b] minimizing sum((y - a*x - b)^2) via the closed-form solution."""
    x = np.asarray(x)
    y = np.asarray(y)
    x_bar = np.mean(x)
    y_bar = np.mean(y)
    a_hat = np.sum((x - x_bar) * (y - y_bar)) / np.sum((x - x_bar) ** 2)
    b_hat = y_bar - a_hat * x_bar
    return [a_hat, b_hat]


def predict(a, b, x):
    """Predicted values y_hat = a*x + b."""
    return a * np.asarray(x) + b


def r2_score(y, y_hat):
    """Coefficient of determination R^2 = 1 - SS_res / SS_tot."""
    y = np.asarray(y)
    y_hat = np.asarray(y_hat)
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot


def main():
    # ---- generate synthetic data from a known model: y = 5x + 2 + noise ----
    rng = np.random.default_rng(0)
    x = rng.uniform(size=100)
    true_a, true_b = 5.0, 2.0
    y = true_a * x + true_b + rng.normal(scale=0.1, size=100)

    # ---- fit from scratch ----
    a_hat, b_hat = regression_parameters(x, y)
    y_hat = predict(a_hat, b_hat, x)
    print(f"From scratch:  a = {a_hat:.4f}, b = {b_hat:.4f}")
    print(f"R^2 = {r2_score(y, y_hat):.4f}")

    # ---- validate against scikit-learn ----
    lm = LinearRegression().fit(x.reshape(-1, 1), y)
    print(f"scikit-learn:  a = {lm.coef_[0]:.4f}, b = {lm.intercept_:.4f}")

    # ---- plot fit and residuals ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    order = np.argsort(x)
    ax1.scatter(x, y, s=15, label="data")
    ax1.plot(x[order], y_hat[order], color="red", label="best fit")
    ax1.set(xlabel="x", ylabel="y", title="Linear regression fit")
    ax1.legend()

    ax2.scatter(x, y - y_hat, s=15)
    ax2.axhline(0, color="red", lw=1)
    ax2.set(xlabel="x", ylabel="residual", title="Residuals")

    fig.tight_layout()
    fig.savefig("linear_regression.png", dpi=120)
    print("Saved plot to linear_regression.png")


if __name__ == "__main__":
    main()
