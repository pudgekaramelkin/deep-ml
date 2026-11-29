import numpy as np

def compute_cross_entropy_loss(
    predicted_probs: np.ndarray,
    true_labels: np.ndarray,
    epsilon=1e-15
) -> float:
    probs = np.sum(predicted_probs * true_labels, axis=1)
    probs = np.clip(probs, epsilon, 1)

    return -np.mean(np.log(probs))