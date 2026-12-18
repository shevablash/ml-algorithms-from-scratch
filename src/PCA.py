import numpy as np
from sklearn.exceptions import NotFittedError

class PCA:
    def __init__(self, n_components=None):
        if n_components is not None:
            if isinstance(n_components, bool):
                raise ValueError("n_components must be None, a positive integer or a float in (0, 1]")
            if isinstance(n_components, int):
                if n_components <= 0:
                    raise ValueError("n_components must be a positive integer")
            elif isinstance(n_components, float):
                if not np.isfinite(n_components) or not 0 < n_components <= 1:
                    raise ValueError("n_components must be in (0, 1]")
            else:
                raise ValueError("n_components must be None, a positive integer or a float in (0, 1]")
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.n_components_ = None

    def fit(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must not be empty")
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError("X must contain numeric values")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        if isinstance(self.n_components, int) and self.n_components > min(X.shape):
            raise ValueError("n_components must not exceed min(n_samples, n_features)")
        X = X.astype(float, copy=False)
        self.mean_ = np.mean(X, axis=0)
        X_cent = X - self.mean_
        cov_mat = (X_cent.T @ X_cent) / X.shape[0]
        values, vecs = np.linalg.eigh(cov_mat)
        sorted_indices = np.argsort(values)[::-1]
        sorted_values = values[sorted_indices]
        sorted_vecs = vecs[:, sorted_indices]
        total_variance = np.sum(sorted_values)
        if total_variance == 0:
            raise ValueError("PCA is undefined for data with zero total variance")
        EV = sorted_values / total_variance
        cumulative_EV = np.cumsum(EV)
        cumulative_EV[-1] = 1.0
        if self.n_components is None:
            self.n_components_ = len(sorted_values)
        elif isinstance(self.n_components, int):
            self.n_components_ = self.n_components
        else:
            self.n_components_ = int(np.searchsorted(cumulative_EV, self.n_components) + 1)
        self.components_ = sorted_vecs[:, :self.n_components_].T
        self.explained_variance_ = sorted_values[:self.n_components_]
        self.explained_variance_ratio_ = EV[:self.n_components_]
        return self

    def transform(self, X):
        if self.components_ is None:
            raise NotFittedError("Model is not fitted yet")
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must not be empty")
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError("X must contain numeric values")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        if X.shape[1] != self.mean_.shape[0]:
            raise ValueError("X has an incorrect number of features")
        X = X.astype(float, copy=False)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
