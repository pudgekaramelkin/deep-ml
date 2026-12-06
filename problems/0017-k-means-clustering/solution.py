import numpy as np

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    points = np.asarray([list(coords) for coords in points])
    initial_centroids = np.asarray(initial_centroids, dtype=np.float64)

    for i in range(max_iterations):
        diff = np.sum((points[:, np.newaxis, :] - initial_centroids[np.newaxis, :, :]) ** 2, axis=-1) # n_s, 1, n_f - 1, k, n_f = n_s, k, n_f

        min_indices = np.argmin(diff, axis=1)

        for index in range(k):
            claster_points = points[min_indices == index]

            if len(claster_points) > 0:
                center = np.mean(claster_points, axis=0)
                initial_centroids[index] = center

    
    return [tuple(value) for value in initial_centroids.tolist()]

from sklearn.cluster import KMeans

def k_means_clustering_sklearn(points, k, initial_centroids, max_iterations):
    model = KMeans(
        n_clusters=k,
        init=np.asarray(initial_centroids, dtype=float),
        max_iter=max_iterations,
        n_init=1,
        algorithm="lloyd"
    )

    model.fit(points)

    return [tuple(value) for value in model.cluster_centers_.tolist()]