import numpy as np
from sklearn.exceptions import NotFittedError

class KMeans:
    def __init__(
        self,
        n_clusters=3,
        max_iter=300,
        tol=1e-4,
        init='k-means++',
        n_init=10,
        random_state=None
    ):
        if not isinstance(n_clusters, int) or isinstance(n_clusters, bool) or n_clusters <= 0:
            raise ValueError("n_clusters must be a positive integer")
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")
        if not isinstance(n_init, int) or isinstance(n_init, bool) or n_init <= 0:
            raise ValueError("n_init must be a positive integer")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be a finite non-negative number")
        if init not in ('random', 'k-means++'):
            raise ValueError("init must be 'random' or 'k-means++'")
        if random_state is not None and (
            not isinstance(random_state, int) or isinstance(random_state, bool) or random_state < 0
        ):
            raise ValueError("random_state must be a non-negative integer or None")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.n_init = n_init
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None

    def _initialize_random(self, X, rng):
        indices = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[indices]

    def _initialize_kmeans_plus(self, X, rng):
        indices = [rng.choice(X.shape[0])]
        for i in range(self.n_clusters - 1):
            dist = np.sum((X[:, np.newaxis, :] - X[indices]) ** 2, axis=2)
            min_dist = np.min(dist, axis=1)
            if np.sum(min_dist) == 0:
                remaining = np.setdiff1d(np.arange(X.shape[0]), indices)
                next_index = rng.choice(remaining)
            else:
                p = min_dist / np.sum(min_dist)
                next_index = rng.choice(X.shape[0], p=p)
            indices.append(next_index)
        return X[indices]

    def fit(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must not be empty")
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError("X must contain numeric values")
        if np.issubdtype(X.dtype, np.complexfloating):
            raise ValueError("X must contain real-valued numbers")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        if X.shape[0] < self.n_clusters:
            raise ValueError("n_samples must be >= n_clusters")
        X = X.astype(float, copy=False)
        rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        best_centers = None
        best_labels = None
        best_n_iter = None
        for _ in range(self.n_init):
            centers = self._initialize_random(X, rng) if self.init == 'random' else self._initialize_kmeans_plus(X, rng)
            err = np.inf
            n_iter = 0
            while (n_iter < self.max_iter) and (err > self.tol):
                labels = np.empty(X.shape[0], dtype=int)
                for i, obj in enumerate(X):
                    dists = np.sum((centers - obj) ** 2, axis=1)
                    best_cluster = np.argmin(dists)
                    labels[i] = best_cluster
                new_centers = np.empty_like(centers)
                for k in range(self.n_clusters):
                    cluster_points = X[labels == k]
                    if len(cluster_points) > 0:
                        new_centers[k] = np.mean(cluster_points, axis=0)
                    else:
                        distances = np.sum((X - centers[labels]) ** 2, axis=1)
                        farthest_idx = np.argmax(distances)
                        new_centers[k] = X[farthest_idx]
                err = np.max(np.linalg.norm(new_centers - centers, axis=1))
                centers = new_centers
                n_iter += 1
            labels = np.empty(X.shape[0], dtype=int)
            for i, obj in enumerate(X):
                dists = np.sum((centers - obj) ** 2, axis=1)
                labels[i] = np.argmin(dists)
            inertia = np.sum((X - centers[labels]) ** 2)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.copy()
                best_labels = labels.copy()
                best_n_iter = n_iter
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        return self

    def predict(self, X):
        if self.cluster_centers_ is None:
            raise NotFittedError("Model is not fitted yet")
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must not be empty")
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError("X must contain numeric values")
        if np.issubdtype(X.dtype, np.complexfloating):
            raise ValueError("X must contain real-valued numbers")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        if X.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError("X has an incorrect number of features")
        X = X.astype(float, copy=False)
        labels = np.empty(X.shape[0], dtype=int)
        for i, obj in enumerate(X):
            dists = np.sum((self.cluster_centers_ - obj) ** 2, axis=1)
            labels[i] = np.argmin(dists)
        return labels

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_
