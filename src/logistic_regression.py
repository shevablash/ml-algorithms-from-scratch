import math
import numpy as np
from sklearn.exceptions import NotFittedError

class LogisticRegression:
    def __init__(
        self,
        learning_rate=0.01,
        n_epochs=1000,
        batch_size=32,
        shuffle=True,
        random_state=None
    ):
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a finite positive number")

        if (
            isinstance(n_epochs, bool)
            or not isinstance(n_epochs, int)
            or n_epochs <= 0
        ):
            raise ValueError("n_epochs must be a positive integer")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

        if not isinstance(shuffle, bool):
            raise ValueError("shuffle must be a boolean")

        if random_state is not None and (
            isinstance(random_state, bool) or not isinstance(random_state, int)
        ):
            raise ValueError("random_state must be an integer or None")
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.random_state = random_state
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
        if not ((y == 0) | (y == 1)).all():
            raise ValueError("y must contain only 0 and 1")
        if not (np.any(y == 0) and np.any(y == 1)):
            raise ValueError("y must contain both classes 0 and 1")
        self.n_features = X.shape[1]
        self.weights = np.zeros(self.n_features)
        self.bias = 0.0
        rng = np.random.default_rng(self.random_state)
        for _ in range (self.n_epochs):
            if self.shuffle:
                indices = rng.permutation(X.shape[0])
            else:
                indices = np.arange(X.shape[0])
            for start in range(0, len(indices), self.batch_size):
                end = start + self.batch_size
                X_batch = X[indices[start:end]]
                y_batch = y[indices[start:end]]
                z = X_batch @ self.weights + self.bias
                p = np.empty_like(z, dtype=float)
                positive = z >= 0
                p[positive] = 1 / (1 + np.exp(-z[positive]))
                exp_z = np.exp(z[~positive])
                p[~positive] = exp_z / (1 + exp_z)
                error = p - y_batch
                nabla_w = (X_batch.T @ error) / len(y_batch)
                nabla_b = np.mean(error)
                self.weights -= self.learning_rate * nabla_w
                self.bias -= self.learning_rate * nabla_b
        return self

    def predict_proba(self, X):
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
        z = X @ self.weights + self.bias
        p = np.empty_like(z, dtype=float)
        positive = z >= 0
        p[positive] = 1 / (1 + np.exp(-z[positive]))
        exp_z = np.exp(z[~positive])
        p[~positive] = exp_z / (1 + exp_z)
        return np.column_stack((1 - p, p))

    def predict(self, X, threshold=0.5):
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or threshold < 0
            or threshold > 1
        ):
            raise ValueError("threshold must be a finite number between 0 and 1")
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)
