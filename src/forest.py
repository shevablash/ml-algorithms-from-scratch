
import numpy as np
from sklearn.exceptions import NotFittedError
from numbers import Integral
from tree import DecisionTreeClassifier

class RandomForestClassifier:
    def __init__(
        self,
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        oob_score=False,
        random_state=None,
    ):
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, Integral) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, Integral)
            or max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")
        if isinstance(min_samples_split, bool) or not isinstance(min_samples_split, Integral) or min_samples_split < 2:
            raise ValueError("min_samples_split must be an integer >= 2")
        if isinstance(min_samples_leaf, bool) or not isinstance(min_samples_leaf, Integral) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        if max_features is not None:
            if isinstance(max_features, bool):
                raise ValueError("max_features must be a positive integer, 'sqrt', 'log2' or None")
            if isinstance(max_features, Integral):
                if max_features < 1:
                    raise ValueError("max_features must be a positive integer")
            elif not isinstance(max_features, str) or max_features not in ("sqrt", "log2"):
                raise ValueError("max_features must be a positive integer, 'sqrt', 'log2' or None")
        if not isinstance(bootstrap, bool):
            raise ValueError("bootstrap must be a boolean")
        if not isinstance(oob_score, bool):
            raise ValueError("oob_score must be a boolean")
        if oob_score and not bootstrap:
            raise ValueError("oob_score requires bootstrap=True")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, Integral)
            or random_state < 0
        ):
            raise ValueError("random_state must be a non-negative integer or None")
        self.n_estimators = int(n_estimators)
        self.criterion = criterion
        self.max_depth = int(max_depth) if max_depth is not None else None
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = int(max_features) if isinstance(max_features, Integral) and not isinstance(max_features, bool) else max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state
        self.estimators_ = None
        self.classes_ = None
        self.n_features_in_ = None
        self.oob_score_ = None

    def fit(self, X, y):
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
        if isinstance(self.max_features, Integral) and self.max_features > X.shape[1]:
            raise ValueError("max_features cannot exceed the number of features")
        oob_score = None
        rng = np.random.default_rng(self.random_state)
        estimators = []
        oob_indices_list = []
        for _ in range(self.n_estimators):
            if self.bootstrap:
                indices = rng.choice(X.shape[0], size=X.shape[0], replace=True)
                X_sample = X[indices]
                y_sample = y[indices]
            else:
                X_sample = X
                y_sample = y
            seed = rng.integers(0, np.iinfo(np.int32).max)
            tree = DecisionTreeClassifier(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(seed),
            )
            tree.fit(X_sample, y_sample)
            estimators.append(tree)
            if self.bootstrap:
                oob_indices = np.setdiff1d(
                    np.arange(X.shape[0]),
                    np.unique(indices)
                )
                oob_indices_list.append(oob_indices)
        if self.oob_score:
            oob_score = self._calculate_oob_score(
                X, y, estimators, oob_indices_list
            )
        self.estimators_ = estimators
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.oob_score_ = oob_score
        return self

    def _calculate_oob_score(self, X, y, estimators, oob_indices_list):
        oob_votes = {i: [] for i in range(X.shape[0])}
        for tree, oob_indices in zip(estimators, oob_indices_list):
            if len(oob_indices) == 0:
                continue
            predictions = tree.predict(X[oob_indices])
            for idx, prediction in zip(oob_indices, predictions):
                oob_votes[idx].append(prediction)
        oob_true = []
        oob_predictions = []
        for idx, votes in oob_votes.items():
            if len(votes) == 0:
                continue
            classes, counts = np.unique(votes, return_counts=True)
            oob_predictions.append(classes[np.argmax(counts)])
            oob_true.append(y[idx])
        if len(oob_true) == 0:
            return None
        return np.mean(np.asarray(oob_predictions) == np.asarray(oob_true))

    def predict(self, X):
        if self.estimators_ is None:
            raise NotFittedError("This RandomForestClassifier instance is not fitted yet")
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] == 0:
            raise ValueError("X must not be empty")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must contain the same number of features as during fitting")
        if not np.issubdtype(X.dtype, np.number) or np.issubdtype(X.dtype, np.bool_):
            raise ValueError("X must contain numeric values")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        predictions = np.array([tree.predict(X) for tree in self.estimators_])
        res = []
        for votes in predictions.T:
            classes, counts = np.unique(votes, return_counts=True)
            res.append(classes[np.argmax(counts)])
        return np.asarray(res)
