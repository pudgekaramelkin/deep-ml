import numpy as np

def precision_numpy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    positive_pred = np.sum(y_pred == 1)

    if positive_pred == 0:
        return 0.0

    true_positive = np.sum((y_pred == 1) & (y_true == 1))

    return true_positive / positive_pred

from sklearn.metrics import precision_score

def precision(y_true, y_pred):
    return precision_score(y_true, y_pred, zero_division=0)