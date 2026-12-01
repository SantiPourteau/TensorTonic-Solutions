import numpy as np

def kmeans_plusplus(X: list, k: int, seed: int = 42) -> list:
    """
    Returns the selected centroid rows in selection order.
    """
    X = np.asarray(X, dtype=np.float64)
    n_samples = len(X)
    rng = np.random.RandomState(seed)

    first = rng.choice(n_samples)
    selected = [first]
    min_distances = np.sum((X - X[first]) ** 2, axis=1)

    for _ in range(1, k):
        total_distance = min_distances.sum()

        if total_distance == 0:
            remaining = np.ones(n_samples, dtype=bool)
            remaining[selected] = False
            index = rng.choice(np.flatnonzero(remaining))
        else:
            probabilities = min_distances / total_distance
            index = rng.choice(n_samples, p=probabilities)

        selected.append(index)
        distances = np.sum((X - X[index]) ** 2, axis=1)
        min_distances = np.minimum(min_distances, distances)

    return X[selected].tolist()
