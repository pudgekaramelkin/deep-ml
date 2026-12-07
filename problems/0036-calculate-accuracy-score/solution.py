import numpy as np

def accuracy_score_numpy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return np.mean(y_true == y_pred)

from sklearn.metrics import accuracy_score as sklearn_accuracy_score

def accuracy_score(y_true, y_pred):
    return sklearn_accuracy_score(y_true, y_pred)