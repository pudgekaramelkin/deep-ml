import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    """
    Generate train/test index splits for k-fold cross-validation.
    
    Args:
        n_samples: Total number of samples in the dataset
        k: Number of folds (default 5)
        shuffle: Whether to shuffle indices before splitting (default True)
    
    Returns:
        List of (train_indices, test_indices) tuples
    """
    indexes = np.arange(n_samples)
    
    if shuffle is True:
        np.random.shuffle(indexes)
    
    result = np.array_split(indexes, k)

    result = [(np.concatenate(result[:i] + result[i+1:]).tolist(), v.tolist()) for i, v in enumerate(result)]
    
    return result
    