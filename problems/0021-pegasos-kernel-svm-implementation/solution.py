import numpy as np

def pegasos_kernel_svm(data: np.ndarray, labels: np.ndarray, kernel='linear', lambda_val=0.01, iterations=100, sigma=1.0) -> tuple:
    """
    Train a kernel SVM using the deterministic Pegasos algorithm.
    
    Args:
        data: Training data of shape (n_samples, n_features)
        labels: Labels of shape (n_samples,) with values in {-1, 1}
        kernel: 'linear' or 'rbf'
        lambda_val: Regularization parameter
        iterations: Number of training iterations
        sigma: RBF kernel bandwidth (only used if kernel='rbf')
    
    Returns:
        Tuple of (alphas, bias) where alphas is a list and bias is a float
    """
    n_samples, n_features = data.shape
    alphas = np.zeros(n_samples)
    bias = 0

    if kernel == 'linear':
        K = data @ data.T
    else:
        distance = np.sum((data[:, np.newaxis, :] - data[np.newaxis, :, :]) ** 2, axis=-1)

        K = np.exp(- (distance / (2 * sigma ** 2)) )
    
    for t in range(1, iterations + 1):
        eta = 1 / (t * lambda_val)
        for i in range(n_samples):
            gi = np.sum(alphas * labels * K[:, i]) + bias

            alphas[i] -= eta * lambda_val * alphas[i]

            if labels[i] * gi < 1:
                alphas[i] += eta
                bias += eta * labels[i]
    
    return (alphas, bias)

from sklearn.svm import SVC

def pegasos_kernel_svm_sklearn(
    data, labels, kernel='linear',
    lambda_val=0.01, iterations=100, sigma=1.0
):
    model = SVC(
        C=1 / (len(data) * lambda_val),
        kernel=kernel,
        gamma=1 / (2 * sigma ** 2),
        max_iter=iterations
    )

    model.fit(data, labels)

    alphas = np.zeros(len(data))
    alphas[model.support_] = np.abs(model.dual_coef_[0])

    return alphas, float(model.intercept_[0])