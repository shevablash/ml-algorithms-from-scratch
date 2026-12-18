import numpy as np
from sklearn.exceptions import NotFittedError
class LinearRegression:
    def __init__(self):
        self.weights = None
        self.bias = None
        self.n_features = None

    def fit(self, X, y):
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty")
        if X.shape[0] != len(y):
            raise ValueError("X and y have inconsistent numbers of samples")
        if (not np.isfinite(X).all()) or (not np.isfinite(y).all()):
            raise ValueError("X and y must contain only finite values")
        ones = np.ones((X.shape[0], 1))
        X_full = np.hstack((X, ones))
        coeff = np.linalg.lstsq(X_full, y, rcond=None)[0]
        self.n_features = X.shape[1]
        self.weights = coeff[:-1]
        self.bias = coeff[-1]
        return self

    def predict(self, X):
        if self.weights is None or self.bias is None:
            raise NotFittedError("Model must be trained before making predictions")
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        if X.shape[1] != self.n_features:
            raise ValueError("Incorrect number of features")
        return X @ self.weights + self.bias
