import numpy as np

def train_neuron(
    features: np.ndarray,
    labels: np.ndarray,
    initial_weights: np.ndarray,
    initial_bias: float,
    learning_rate: float,
    epochs: int
):
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)

    w = np.array(initial_weights, dtype=float, copy=True)
    b = initial_bias

    n_samples = len(X)
    mse_values = []

    for _ in range(epochs):
        z = X @ w + b
        a = 1 / (1 + np.exp(-z))

        mse = np.mean((a - y) ** 2)
        mse_values.append(round(float(mse), 4))

        d_a = 2 * (a - y) / n_samples
        d_z = d_a * a * (1 - a)

        d_w = X.T @ d_z
        d_b = np.sum(d_z)

        w -= learning_rate * d_w
        b -= learning_rate * d_b

    return np.round(w, 4), round(float(b), 4), mse_values