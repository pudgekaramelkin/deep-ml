import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    n_samples, n_features = data.shape

    data = (data - np.mean(data, axis=0)) / np.std(data, axis=0)    
    cov = (data.T @ data) / n_samples

    w, v = np.linalg.eigh(cov)

    v = v[:, ::-1][:, :k]

    indices = np.argmax(np.abs(v) > 1e-10, axis=0)
    signs = np.sign(v[indices, np.arange(k)])
    v = v * signs

    return np.round(v, 4)