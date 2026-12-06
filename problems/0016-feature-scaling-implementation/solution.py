import numpy as np

def feature_scaling_numpy(data: np.ndarray) -> (np.ndarray, np.ndarray):
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    min_features = np.min(data, axis=0)
    max_features = np.max(data, axis=0)

    standardized_data = (data - mean) / std
    normalized_data = (data - min_features) / (max_features - min_features)
    return np.round(standardized_data, 4), np.round(normalized_data, 4)

from sklearn.preprocessing import StandardScaler, MinMaxScaler

def feature_scaling(data: np.ndarray):
    standardized_data = StandardScaler().fit_transform(data)
    normalized_data = MinMaxScaler().fit_transform(data)

    return np.round(standardized_data, 4), np.round(normalized_data, 4)