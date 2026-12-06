import numpy as np
import pandas as pd

def to_categorical_numpy(x, n_col=None):
    x = np.asarray(x)
    if n_col is None:
        n_col = int(np.max(x)) + 1
        
    return np.eye(n_col)[x]

from sklearn.preprocessing import OneHotEncoder

def to_categorical(x, n_col=None):
    x = np.asarray(x)

    if n_col is None:
        n_col = int(np.max(x)) + 1

    encoder = OneHotEncoder(
        categories=[np.arange(n_col)],
        sparse_output=False
    )

    return encoder.fit_transform(x.reshape(-1, 1))
