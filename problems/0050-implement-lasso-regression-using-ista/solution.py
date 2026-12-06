import numpy as np

def soft_threshold(w: np.ndarray, threshold: float) -> np.ndarray:
    """Apply soft-thresholding operator element-wise.
    
    S(w, λ) = sign(w) * max(|w| - λ, 0)
    
    Args:
        w: Input array
        threshold: Threshold value λ
    
    Returns:
        Soft-thresholded array where:
        - Values with |w| > λ are shrunk toward zero by λ
        - Values with |w| ≤ λ become exactly zero
    """
    return np.sign(w) * np.maximum(np.abs(w) - threshold, 0)

def l1_regularization_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float = 0.1, learning_rate: float = 0.01, max_iter: int = 1000, tol: float = 1e-4) -> tuple:
    """
    Implement Lasso Regression using ISTA (Iterative Shrinkage-Thresholding Algorithm).
    
    ISTA alternates between:
    1. Gradient step on MSE loss: w_temp = w - lr * gradient_mse
    2. Proximal step (soft-thresholding): w_new = soft_threshold(w_temp, lr * alpha)
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Target vector of shape (n_samples,)
        alpha: L1 regularization strength
        learning_rate: Step size for gradient descent
        max_iter: Maximum iterations
        tol: Convergence tolerance on weight change
    
    Returns:
        tuple: (weights, bias)
    
    Note: The bias term is NOT regularized.
    """
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0

    for i in range(max_iter):
        predictions = X @ weights + bias
        errors = predictions - y

        gradient_w = (X.T @ errors) / n_samples
        gradient_b = np.sum(errors) / n_samples

        weights_temp = weights - gradient_w * learning_rate
        weights_new = soft_threshold(weights_temp, learning_rate * alpha)

        bias -= gradient_b * learning_rate

        diff = np.linalg.norm(weights_new - weights)
        weights = weights_new

        if diff < tol:
            break
    
    return (weights, bias)

from sklearn.linear_model import Lasso

def l1_regularization_gradient_descent_sklearn(
    X, y, alpha=0.1, learning_rate=0.01,
    max_iter=1000, tol=1e-4
):
    model = Lasso(
        alpha=alpha,
        max_iter=max_iter,
        tol=tol
    )

    model.fit(X, y)

    return model.coef_, model.intercept_