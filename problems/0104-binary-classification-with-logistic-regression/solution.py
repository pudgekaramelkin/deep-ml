import numpy as np

def predict_logistic_numpy(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """
    Implements binary classification prediction using Logistic Regression.

    Args:
        X: Input feature matrix (shape: N x D)
        weights: Model weights (shape: D)
        bias: Model bias

    Returns:
        Binary predictions (0 or 1)
    """
    predict = X @ weights + bias
    sigmoid = 1 / (1 + np.exp(-predict))

    return (sigmoid >= 0.5).astype(int)

from sklearn.linear_model import LogisticRegression

def predict_logistic(X, weights, bias):
    model = LogisticRegression()

    model.coef_ = np.asarray(weights, dtype=float).reshape(1, -1)
    model.intercept_ = np.array([bias], dtype=float)
    model.classes_ = np.array([0, 1])
    model.n_features_in_ = X.shape[1]

    probabilities = model.predict_proba(X)[:, 1]

    return (probabilities >= 0.5).astype(int)