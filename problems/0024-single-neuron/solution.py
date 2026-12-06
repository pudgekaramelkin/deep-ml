import numpy as np

def single_neuron_model_numpy(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    features = np.asarray(features)
    labels = np.asarray(labels)
    weights = np.asarray(weights)
    bias = np.asarray(bias)

    predict = features @ weights + bias
    probabilities = 1 / (1 + np.exp(-predict))

    mse = np.mean((probabilities - labels) ** 2)

    return probabilities.tolist(), float(mse)

from scipy.special import expit
from sklearn.metrics import mean_squared_error

def single_neuron_model(features, labels, weights, bias):
    probabilities = expit(np.asarray(features) @ weights + bias)
    mse = mean_squared_error(labels, probabilities)

    return probabilities.tolist(), float(mse)