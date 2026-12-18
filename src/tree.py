import numpy as np
from sklearn.exceptions import NotFittedError

class DecisionTreeClassifier:
    def __init__(
        self,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features = None,
        random_state = None
    ):
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")
        if (
            isinstance(min_samples_split, bool)
            or not isinstance(min_samples_split, int)
            or min_samples_split < 2
        ):
            raise ValueError("min_samples_split must be an integer >= 2")
        if (
            isinstance(min_samples_leaf, bool)
            or not isinstance(min_samples_leaf, int)
            or min_samples_leaf < 1
        ):
            raise ValueError("min_samples_leaf must be a positive integer")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, int)
        ):
            raise ValueError("random_state must be an integer or None")
        if max_features is not None:
            if isinstance(max_features, bool):
                raise ValueError("max_features must be a positive integer, 'sqrt', 'log2' or None")
            if isinstance(max_features, int):
                if max_features < 1:
                    raise ValueError("max_features must be a positive integer")
            elif max_features not in ("sqrt", "log2"):
                raise ValueError("max_features must be a positive integer, 'sqrt', 'log2' or None")
        self.max_features = max_features
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.classes_ = None
        self.n_features_in_ = None
        self.tree_ = None

    def _gini(self, y):
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1 - np.sum(probabilities ** 2)

    def _entropy(self, y):
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return -np.sum(probabilities * np.log2(probabilities))

    def _impurity(self, y):
        if self.criterion == "gini":
            return self._gini(y)
        return self._entropy(y)

    def _best_split(self, X, y):
        best_gain = 0
        best_feature = None
        best_threshold = None
        if self.max_features is None:
            n_features = X.shape[1]
        elif self.max_features == 'sqrt':
            n_features = int(np.sqrt(X.shape[1]))
        elif self.max_features == 'log2':
            n_features = max(1, int(np.log2(X.shape[1])))
        else:
            n_features = self.max_features
        features = self.rng.choice(X.shape[1], size=n_features, replace=False)
        for feat in features:
            values = np.unique(X[:, feat])
            thresholds = (values[:-1] + values[1:]) / 2
            for threshold in thresholds:
                left_mask = X[:, feat] <= threshold
                right_mask = ~left_mask
                y_left = y[left_mask]
                y_right = y[right_mask]
                if (len(y_left) < self.min_samples_leaf) or (len(y_right) < self.min_samples_leaf):
                    continue
                inf_split = len(y_left) / len(y) * self._impurity(y_left) + len(y_right) / len(y) * self._impurity(y_right)
                gain = self._impurity(y) - inf_split
                if gain > best_gain :
                    best_gain = gain
                    best_feature = feat
                    best_threshold = threshold
        return best_gain, best_feature, best_threshold

    def _build_tree(self, X, y, depth):
          classes, counts = np.unique(y, return_counts=True)
          majority_class = classes[np.argmax(counts)]
          if (len(classes) == 1
              or (self.max_depth is not None and depth >= self.max_depth)
              or len(y) < self.min_samples_split
              ):
              return {"feature": None,
                      "threshold": None,
                      "left": None,
                      "right": None,
                      "value": majority_class
                      }
          best_gain, best_feature, best_threshold = self._best_split(X, y)
          if best_feature is None:
              return {"feature": None,
                      "threshold": None,
                      "left": None,
                      "right": None,
                      "value": majority_class
                      }
          left_mask = X[:, best_feature] <= best_threshold
          right_mask = ~left_mask
          X_left = X[left_mask]
          X_right = X[right_mask]
          y_left = y[left_mask]
          y_right = y[right_mask]
          left_child = self._build_tree(X_left, y_left, depth + 1)
          right_child = self._build_tree(X_right, y_right, depth + 1)
          return {"feature": best_feature,
                  "threshold": best_threshold,
                  "left": left_child,
                  "right": right_child,
                  "value": None
                  }

    def fit(self, X, y):
        self.rng = np.random.default_rng(self.random_state)
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array")
        if X.shape[0] == 0:
            raise ValueError("X must not be empty")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if isinstance(self.max_features, int) and self.max_features > X.shape[1]:
            raise ValueError("max_features cannot exceed the number of features")
        if len(y) != X.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if not np.issubdtype(X.dtype, np.number) or np.issubdtype(X.dtype, np.bool_):
            raise ValueError("X must contain numeric values")
        if not np.issubdtype(y.dtype, np.number) or np.issubdtype(y.dtype, np.bool_):
            raise ValueError("y must contain numeric class labels")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values")
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.tree_ = self._build_tree(X, y, depth=0)
        return self

    def _predict_one(self, x):
        node = self.tree_
        while node["value"] is None:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["value"]

    def predict(self, X):
        if self.tree_ is None:
            raise NotFittedError("Model is not fitted yet")
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features as during fit")
        if not np.issubdtype(X.dtype, np.number) or np.issubdtype(X.dtype, np.bool_):
            raise ValueError("X must contain numeric values")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        return np.array([self._predict_one(x) for x in X])
