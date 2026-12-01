import numpy as np

def kmeans(X: list, k: int, max_iters: int = 100, seed: int = 42) -> tuple:
    """
    Returns cluster labels and the final centroid matrix.
    """
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.RandomState(seed)
    centroids = X[rng.choice(len(X), size=k, replace=False)]

    for _ in range(max_iters):
        distances = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distances, axis=1)
        new_centroids = centroids.copy()

        for cluster in range(k):
            points = X[labels == cluster]
            if len(points) > 0:
                new_centroids[cluster] = points.mean(axis=0)

        converged = np.allclose(centroids, new_centroids)
        centroids = new_centroids
        if converged:
            break

    distances = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distances, axis=1)
    return labels.tolist(), centroids.tolist()
