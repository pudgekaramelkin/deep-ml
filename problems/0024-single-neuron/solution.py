import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    features = np.asarray(features)
    labels = np.asarray(labels)
    weights = np.asarray(weights)
    bias = np.asarray(bias)

    probabilities = []
    mse = 0

    predict = features @ weights + bias
    probabilities = 1 / (1 + np.exp(-predict))

    mse = np.mean((probabilities - labels) ** 2)

    return probabilities.tolist(), float(mse)