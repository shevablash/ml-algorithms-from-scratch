import numpy as np
import math
from sklearn.exceptions import NotFittedError
class KNNClassifier:
    def __init__(
        self,
        n_neighbors=5,
        metric="euclidean",
        weights="uniform",
        p=2
    ):
        if (
            isinstance(n_neighbors, bool)
            or not isinstance(n_neighbors, int)
            or n_neighbors <= 0
        ):
            raise ValueError('Number of neighbors must be a positive, non-boolean integer')
        if metric not in ("euclidean", "manhattan", "minkowski"):
            raise ValueError('Invalid type of metric')
        if weights not in ("uniform", "distance"):
            raise ValueError('Invalid type of weights preprocessor')
        if (
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or p < 1
        ):
            raise ValueError("p must be a finite number greater than or equal to 1")
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.p = p
        self.X_train = None
        self.y_train = None
        self.classes_ = None

    def fit(self, X, y):
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            raise ValueError("X must be a 2D NumPy array")
        if not isinstance(y, np.ndarray) or y.ndim != 1:
            raise ValueError("y must be a 1D NumPy array")
        if X.shape[0] == 0 or y.shape[0] == 0:
            raise ValueError("Training data must not be empty")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least 1 feature")
        if not np.issubdtype(y.dtype, np.number):
            raise ValueError("y must contain numeric class labels")
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError("X must contain numeric values")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values")
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("y must contain at least two classes")
        if self.n_neighbors > X.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training samples")
        self.X_train = X.copy()
        self.y_train = y.copy()
        self.classes_ = classes
        return self

    def _compute_distances(self, x):
        diff = self.X_train - x
        if self.metric == 'euclidean':
            distances = np.sqrt(np.sum(diff ** 2, axis=1))
        elif self.metric == 'manhattan':
            distances = np.sum(np.abs(diff), axis=1)
        elif self.metric == 'minkowski':
            distances = (np.sum(np.abs(diff) ** self.p, axis=1)) ** (1/self.p)
        return distances

    def _get_neighbors(self, distances):
        prep = np.argpartition(distances, self.n_neighbors - 1)[:self.n_neighbors]
        indices = prep[np.argsort(distances[prep])]
        return indices, distances[indices]

    def predict_proba(self, X):
        if self.classes_ is None:
            raise NotFittedError("Model must be fitted before prediction")
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            raise ValueError("X must be a 2D NumPy array")
        if X.shape[0] == 0:
            raise ValueError("X must not be empty")
        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError("X must have the same number of features as training data")
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError("X must contain numeric values")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        probabilities = np.zeros((X.shape[0], len(self.classes_)))
        for i, x in enumerate(X):
            distances = self._compute_distances(x)
            neighbor_indices, neighbor_distances = self._get_neighbors(distances)
            neighbor_classes = self.y_train[neighbor_indices]
            weights = np.ones(self.n_neighbors)
            if self.weights == 'distance':
                if np.any(neighbor_distances == 0):
                    weights = (neighbor_distances == 0).astype(float)
                else:
                    weights = 1 / neighbor_distances
            class_weights = np.array([
                np.sum(weights[neighbor_classes == cls])
                for cls in self.classes_
            ])
            probabilities[i] = class_weights / np.sum(weights)
        return probabilities

    def predict(self, X):
        probs = self.predict_proba(X)
        res_prob = np.argmax(probs, axis=1)
        return self.classes_[res_prob]
