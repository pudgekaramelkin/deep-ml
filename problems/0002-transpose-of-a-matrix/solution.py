def transpose_matrix_manual(a: list[list[int | float]]) -> list[list[int | float]]:
   return [list(col) for col in zip(*a)]

import numpy as np

def transpose_matrix(a: list[list[int | float]]) -> list[list[int | float]]:
   a = np.asarray(a)
   return a.T.tolist()