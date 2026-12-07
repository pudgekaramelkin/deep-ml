import numpy as np

def recall_numpy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    positive_true = np.sum(y_true == 1)

    if positive_true == 0:
        return 0.0

    tp = np.sum((y_true == 1) & (y_pred == 1))

    return tp / positive_true

from sklearn.metrics import recall_score

def recall(y_true, y_pred):
    return recall_score(y_true, y_pred, zero_division=0)