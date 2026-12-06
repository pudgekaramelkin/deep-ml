import numpy as np

def confusion_matrix(data):
    data = np.asarray(data).reshape(-1, 2)
    combinations = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])

    matches = data[:, np.newaxis, :] == combinations[np.newaxis, :, :]
    matches = np.all(matches, axis=-1)
    counts = np.sum(matches, axis=0)

    return counts.reshape(2, 2).tolist()