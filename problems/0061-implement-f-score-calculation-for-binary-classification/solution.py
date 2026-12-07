import numpy as np

def f_score_numpy(y_true, y_pred, beta):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    numerator = (1 + beta ** 2) * tp
    denominator = numerator + beta ** 2 * fn + fp

    if denominator == 0:
        return 0.0

    return np.round(numerator / denominator, 3)

from sklearn.metrics import fbeta_score

def f_score(y_true, y_pred, beta):
    return round(
        fbeta_score(y_true, y_pred, beta=beta, zero_division=0),
        3
    )