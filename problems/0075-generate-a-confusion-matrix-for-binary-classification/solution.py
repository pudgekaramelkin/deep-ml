import numpy as np

def confusion_matrix_numpy(data):
    data = np.asarray(data).reshape(-1, 2)
    combinations = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])

    matches = data[:, np.newaxis, :] == combinations[np.newaxis, :, :] # n_s, 1, 2 -> 1, 4, 2 => n_s, 4, 2
    matches = np.all(matches, axis=-1)
    counts = np.sum(matches, axis=0)

    return counts.reshape(2, 2).tolist()

from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix

def confusion_matrix(data):
    data = np.asarray(data).reshape(-1, 2)

    y_true = data[:, 0]
    y_pred = data[:, 1]

    return sklearn_confusion_matrix(
        y_true, y_pred, labels=[1, 0]
    ).tolist()