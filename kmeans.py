"""
k-means clustering implemented from scratch.

Implements Lloyd's algorithm (assign points to nearest centroid, recompute
centroids, repeat until the distortion converges) and uses an elbow plot of
distortion vs. k to choose the number of clusters.

Demonstrated on the public 8x8 handwritten-digits dataset bundled with
scikit-learn; the recovered cluster centers are reshaped to 8x8 and saved as
images, which visibly resemble digits.

Run:
    python kmeans.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits


def kmeans(X, k, max_iter=100, seed=0):
    """
    Lloyd's algorithm.

    Returns
    -------
    centroids : (k, d) array of cluster centers
    labels    : (n,)  array of cluster assignments
    distortions : list of mean squared distance to assigned centroid per iteration
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    centroids = X[rng.choice(n, k, replace=False)]
    labels = np.zeros(n, dtype=int)
    distortions = []

    for _ in range(max_iter):
        # assignment step
        for i in range(n):
            labels[i] = np.argmin(np.linalg.norm(X[i] - centroids, axis=1))

        # update step
        new_centroids = np.zeros((k, d))
        for j in range(k):
            members = X[labels == j]
            new_centroids[j] = members.mean(axis=0) if len(members) else centroids[j]
        centroids = new_centroids

        # distortion
        dist = np.mean([np.linalg.norm(X[i] - centroids[labels[i]]) ** 2 for i in range(n)])
        distortions.append(dist)
        if len(distortions) > 1 and np.isclose(distortions[-1], distortions[-2]):
            break

    return centroids, labels, distortions


def main():
    X, _ = load_digits(return_X_y=True)
    X = X / X.max()  # normalize to [0, 1]

    # ---- cluster into 10 groups and visualize the centers ----
    centroids, labels, _ = kmeans(X, k=10, seed=0)
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.5))
    for j, ax in enumerate(axes.flat):
        ax.imshow(centroids[j].reshape(8, 8), cmap="gray")
        ax.set_title(f"cluster {j}", fontsize=8)
        ax.axis("off")
    fig.suptitle("k-means cluster centers (k=10)")
    fig.tight_layout()
    fig.savefig("kmeans_centers.png", dpi=120)

    # ---- elbow plot over k = 1..20 ----
    ks = range(1, 21)
    final_distortion = [kmeans(X, k, seed=0)[2][-1] for k in ks]
    plt.figure(figsize=(6, 4))
    plt.plot(list(ks), final_distortion, marker="o")
    plt.xlabel("k (number of clusters)")
    plt.ylabel("final distortion")
    plt.title("Elbow plot")
    plt.tight_layout()
    plt.savefig("kmeans_elbow.png", dpi=120)
    print("Saved kmeans_centers.png and kmeans_elbow.png")


if __name__ == "__main__":
    main()
