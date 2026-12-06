import numpy as np

def k_nearest_neighbors_numpy(points, query_point, k):
    """
    Find k nearest neighbors to a query point
    
    Args:
        points: List of tuples representing points [(x1, y1), (x2, y2), ...]
        query_point: Tuple representing query point (x, y)
        k: Number of nearest neighbors to return
    
    Returns:
        List of k nearest neighbor points as tuples
        When distances are tied, points appearing earlier in the input list come first.
    """
    query_point = np.asarray(query_point)
    points = np.asarray(points)

    difference = np.linalg.norm(query_point - points, axis=1)
    
    idx = np.argsort(difference, axis=0, kind='stable')[:k]

    return [tuple(arr) for arr in points[idx]]

from sklearn.neighbors import NearestNeighbors

def k_nearest_neighbors(points, query_point, k):
    points = np.asarray(points)
    query_point = np.asarray(query_point).reshape(1, -1)

    model = NearestNeighbors(
        n_neighbors=k,
        algorithm="brute",
        metric="euclidean"
    )

    model.fit(points)

    distances, indices = model.kneighbors(query_point)

    return [tuple(arr) for arr in points[indices[0]]]