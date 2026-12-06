import numpy as np 

def confusion_matrix(data):
    data = np.asarray(data)

    result = np.zeros((2, 2), dtype=np.int64)

    tp = np.sum(np.all(data == [1, 1], axis=1), axis=0)
    tn = np.sum(np.all(data == [0, 0], axis=1), axis=0)
    fp = np.sum(np.all(data == [0, 1], axis=1), axis=0)
    fn = np.sum(np.all(data == [1, 0], axis=1), axis=0)

    result = [[tp, fn], [fp, tn]]

    return list(result)
