import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from tree import DecisionTreeClassifier

@pytest.fixture
def X():
    return np.array([
        [1, 2],
        [2, 1],
        [3, 2],
        [4, 3],
        [5, 4],
        [6, 3],
    ], dtype=float)


@pytest.fixture
def y():
    return np.array([0, 0, 0, 1, 1, 1])


# Constructor

@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_valid_criterion(criterion):
    model = DecisionTreeClassifier(criterion=criterion)
    assert model.criterion == criterion


@pytest.mark.parametrize("criterion", ["invalid", "", None, 1])
def test_invalid_criterion(criterion):
    with pytest.raises(ValueError):
        DecisionTreeClassifier(criterion=criterion)


@pytest.mark.parametrize("max_depth", [0, -1, 1.5, True, "2"])
def test_invalid_max_depth(max_depth):
    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_depth=max_depth)


@pytest.mark.parametrize("min_samples_split", [0, 1, -1, 2.5, True])
def test_invalid_min_samples_split(min_samples_split):
    with pytest.raises(ValueError):
        DecisionTreeClassifier(min_samples_split=min_samples_split)


@pytest.mark.parametrize("min_samples_leaf", [0, -1, 1.5, True])
def test_invalid_min_samples_leaf(min_samples_leaf):
    with pytest.raises(ValueError):
        DecisionTreeClassifier(min_samples_leaf=min_samples_leaf)


# Impurity

def test_gini():
    model = DecisionTreeClassifier(criterion="gini")
    result = model._gini(np.array([0, 0, 0, 1, 1]))
    assert result == pytest.approx(0.48)


def test_entropy():
    model = DecisionTreeClassifier(criterion="entropy")
    result = model._entropy(np.array([0, 0, 0, 1, 1]))
    assert result == pytest.approx(0.97095, abs=1e-4)


def test_impurity_pure_node():
    model = DecisionTreeClassifier()
    assert model._impurity(np.array([1, 1, 1])) == pytest.approx(0)


# Fit validation

def test_fit_returns_self(X, y):
    model = DecisionTreeClassifier()
    assert model.fit(X, y) is model


@pytest.mark.parametrize("X_bad", [
    np.array([1, 2, 3]),
    np.empty((3, 0)),
    np.empty((0, 2)),
])
def test_fit_invalid_X_shape(X_bad):
    model = DecisionTreeClassifier()
    with pytest.raises(ValueError):
        model.fit(X_bad, np.array([0, 1, 0]))


def test_fit_invalid_y_shape(X):
    model = DecisionTreeClassifier()
    with pytest.raises(ValueError):
        model.fit(X, np.array([[0, 1, 0, 1, 0, 1]]))


def test_fit_mismatched_samples(X):
    model = DecisionTreeClassifier()
    with pytest.raises(ValueError):
        model.fit(X, np.array([0, 1]))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_fit_non_finite_X(X, y, bad_value):
    X_bad = X.copy()
    X_bad[0, 0] = bad_value
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(X_bad, y)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_fit_non_finite_y(X, y, bad_value):
    y_bad = y.astype(float)
    y_bad[0] = bad_value
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(X, y_bad)


@pytest.mark.parametrize("X_bad", [
    np.array([["a"], ["b"]]),
    np.array([[True], [False]]),
])
def test_fit_non_numeric_X(X_bad):
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(X_bad, np.array([0, 1]))


@pytest.mark.parametrize("y_bad", [
    np.array(["cat", "dog"]),
    np.array([True, False]),
])
def test_fit_non_numeric_y(y_bad):
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(np.array([[1], [2]]), y_bad)


# Predict validation

def test_predict_before_fit():
    model = DecisionTreeClassifier()
    with pytest.raises(NotFittedError):
        model.predict(np.array([[1, 2]]))


def test_predict_invalid_dimensions(X, y):
    model = DecisionTreeClassifier().fit(X, y)
    with pytest.raises(ValueError):
        model.predict(np.array([1, 2]))


def test_predict_wrong_number_of_features(X, y):
    model = DecisionTreeClassifier().fit(X, y)
    with pytest.raises(ValueError):
        model.predict(np.array([[1, 2, 3]]))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_predict_non_finite_X(X, y, bad_value):
    model = DecisionTreeClassifier().fit(X, y)
    X_bad = X.copy()
    X_bad[0, 0] = bad_value
    with pytest.raises(ValueError):
        model.predict(X_bad)


def test_predict_non_numeric_X(X, y):
    model = DecisionTreeClassifier().fit(X, y)
    with pytest.raises(ValueError):
        model.predict(np.array([["a", "b"]]))


def test_predict_returns_numpy_array(X, y):
    model = DecisionTreeClassifier().fit(X, y)
    assert isinstance(model.predict(X), np.ndarray)


# Attributes

def test_fit_attributes(X, y):
    model = DecisionTreeClassifier().fit(X, y)
    np.testing.assert_array_equal(model.classes_, np.array([0, 1]))
    assert model.n_features_in_ == 2
    assert model.tree_ is not None

def test_pure_node():
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([2, 2, 2])
    model = DecisionTreeClassifier()
    model.fit(X, y)
    assert model.tree_["feature"] is None
    assert model.tree_["value"] == 2
    np.testing.assert_array_equal(model.predict(X), y)

def test_max_depth():
    X = np.array([[0, 0], [1, 1]])
    y = np.array([3, 4])
    model = DecisionTreeClassifier(max_depth=1)
    model.fit(X, y)
    assert model.tree_['value'] is None
    assert model.tree_["left"]["value"] is not None
    assert model.tree_["right"]["value"] is not None

def test_min_samples_leaf():
    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 1, 0, 1])
    model = DecisionTreeClassifier(min_samples_leaf=2)
    model.fit(X, y)
    assert model.tree_["feature"] is None
    assert model.tree_["value"] == 0

def test_multiclass():
    X = np.array([[1], [2], [5], [6], [9], [10]])
    y = np.array([0, 0, 1, 1, 2, 2])
    model = DecisionTreeClassifier()
    model.fit(X, y)
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    np.testing.assert_array_equal(model.predict(X), y)

def test_unusual_classes():
    X = np.array([[1], [2], [5], [6], [9], [10]])
    y = np.array([-1, -1, 0.5, 0.5, 2.7, 2.7])
    model = DecisionTreeClassifier()
    model.fit(X, y)
    np.testing.assert_array_equal(model.classes_, [-1, 0.5, 2.7])
    np.testing.assert_array_equal(model.predict(X), y)

def test_tiebreak():
    X = np.array([[0, 0], [0, 0]])
    y = np.array([3, 1])
    model = DecisionTreeClassifier()
    model.fit(X, y)
    assert model.tree_["feature"] is None
    assert model.tree_["value"] == 1

@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_criteria(criterion):
    X = np.array([[1], [2], [5], [6]])
    y = np.array([0, 0, 1, 1])
    model = DecisionTreeClassifier(criterion=criterion)
    model.fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
