"""
A two-layer neural network implemented from scratch in JAX.

Defines the forward pass (two ReLU hidden layers), a loss, and a gradient-descent
training loop using JAX automatic differentiation (jax.grad) -- no high-level
deep-learning framework is used for the model itself.

Two demos:
  1. Regression: fit the nonlinear function f(x) = sin(7x).
  2. Classification: classify the public 8x8 handwritten-digits dataset
     (softmax output + cross-entropy loss), reaching ~95%+ test accuracy.

Run:
    pip install jax jaxlib scikit-learn matplotlib
    python neural_net_jax.py
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, vmap
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# ----------------------------------------------------------------------
# Core network: f(x) = W3 @ relu(W2 @ relu(W1 @ x + b1) + b2) + b3
# ----------------------------------------------------------------------
def relu(x):
    return jnp.maximum(0.0, x)


def forward(x, params):
    W1, W2, W3, b1, b2, b3 = params
    h1 = relu(jnp.dot(W1, x) + b1)
    h2 = relu(jnp.dot(W2, h1) + b2)
    return jnp.dot(W3, h2) + b3


def init_params(in_dim, hidden, out_dim, seed=42):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    # He-style scaling
    W1 = jax.random.normal(k1, (hidden, in_dim)) * jnp.sqrt(2.0 / in_dim)
    W2 = jax.random.normal(k2, (hidden, hidden)) * jnp.sqrt(2.0 / hidden)
    W3 = jax.random.normal(k3, (out_dim, hidden)) * jnp.sqrt(2.0 / hidden)
    b1 = jnp.zeros((hidden,))
    b2 = jnp.zeros((hidden,))
    b3 = jnp.zeros((out_dim,))
    return [W1, W2, W3, b1, b2, b3]


def sgd_step(params, grads, lr):
    return [p - lr * g for p, g in zip(params, grads)]


# ----------------------------------------------------------------------
# Demo 1: regression on f(x) = sin(7x)
# ----------------------------------------------------------------------
def run_regression():
    rng = np.random.default_rng(0)
    X = np.sort(rng.uniform(size=100))
    Y = np.sin(7 * X) + rng.normal(scale=0.05, size=100)

    def mse(x, y, params):
        return jnp.mean((y - forward(x, params)) ** 2)

    def batch_loss(params, X, Y):
        return jnp.mean(vmap(mse, in_axes=(0, 0, None))(X, Y, params))

    grad_fn = jax.jit(grad(batch_loss))
    params = init_params(1, 16, 1)
    Xc = X.reshape(-1, 1)
    Yc = Y.reshape(-1, 1)

    for epoch in range(2000):
        params = sgd_step(params, grad_fn(params, Xc, Yc), lr=0.1)
        if epoch % 500 == 0:
            print(f"  [regression] epoch {epoch}: loss = {batch_loss(params, Xc, Yc):.4f}")
    print(f"  [regression] final loss = {batch_loss(params, Xc, Yc):.4f}")


# ----------------------------------------------------------------------
# Demo 2: digit classification (softmax + cross-entropy)
# ----------------------------------------------------------------------
def run_classification():
    X, y = load_digits(return_X_y=True)
    X = X / X.max()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    num_classes = 10
    Y_tr = jnp.eye(num_classes)[y_tr]

    def softmax(z):
        z = z - jnp.max(z)
        e = jnp.exp(z)
        return e / jnp.sum(e)

    def forward_clf(x, params):
        return softmax(forward(x, params))

    def ce(x, y_onehot, params):
        p = forward_clf(x, params)
        return -jnp.sum(y_onehot * jnp.log(p + 1e-8))

    def batch_loss(params, X, Y):
        return jnp.mean(vmap(ce, in_axes=(0, 0, None))(X, Y, params))

    grad_fn = jax.jit(grad(batch_loss))
    params = init_params(X.shape[1], 32, num_classes)

    for epoch in range(1000):
        params = sgd_step(params, grad_fn(params, X_tr, Y_tr), lr=0.1)
        if epoch % 200 == 0:
            print(f"  [classification] epoch {epoch}: loss = {batch_loss(params, X_tr, Y_tr):.4f}")

    preds = np.array([int(jnp.argmax(forward_clf(x, params))) for x in X_te])
    acc = np.mean(preds == y_te)
    print(f"  [classification] test accuracy = {acc:.3f}")


def main():
    print("Demo 1: regression on sin(7x)")
    run_regression()
    print("\nDemo 2: handwritten-digit classification")
    run_classification()


if __name__ == "__main__":
    main()
