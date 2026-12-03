import numpy as np

def dbscan(X: list, eps: float = 0.5, min_samples: int = 5) -> list:
    """
    Returns cluster labels with minus one for noise.
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    enqueued = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue

        visited[i] = True
        distances = np.linalg.norm(X - X[i], axis=1)
        neighbors = np.flatnonzero(distances <= eps)

        if len(neighbors) < min_samples:
            continue

        labels[i] = cluster_id
        queue = []

        for j in neighbors:
            if not enqueued[j]:
                queue.append(j)
                enqueued[j] = True

        head = 0
        while head < len(queue):
            j = queue[head]
            head += 1

            if not visited[j]:
                visited[j] = True
                distances = np.linalg.norm(X - X[j], axis=1)
                neighbors = np.flatnonzero(distances <= eps)

                if len(neighbors) >= min_samples:
                    for k in neighbors:
                        if not enqueued[k]:
                            queue.append(k)
                            enqueued[k] = True

            if labels[j] == -1:
                labels[j] = cluster_id

        cluster_id += 1

    return labels.tolist()
