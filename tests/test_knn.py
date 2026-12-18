import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from knn import KNNClassifier

@pytest.fixture
def X():
    return np.array([[1.0, 2.0], [2.0, 3.0], [5.0, 6.0], [6.0, 7.0]])

@pytest.fixture
def y():
    return np.array([0, 0, 1, 1])

@pytest.fixture
def model():
    return KNNClassifier(n_neighbors=2)

def test_default_parameters():
    model = KNNClassifier()
    assert model.n_neighbors == 5
    assert model.metric == "euclidean"
    assert model.weights == "uniform"
    assert model.p == 2

def test_custom_parameters():
    model = KNNClassifier(n_neighbors=3, metric="manhattan", weights="distance", p=3)
    assert model.n_neighbors == 3
    assert model.metric == "manhattan"
    assert model.weights == "distance"
    assert model.p == 3

@pytest.mark.parametrize("kwargs", [
    {"n_neighbors": 0},
    {"n_neighbors": -1},
    {"n_neighbors": 1.5},
    {"n_neighbors": True},
    {"metric": "invalid"},
    {"weights": "invalid"},
    {"p": 0},
    {"p": -1},
    {"p": float("inf")},
    {"p": float("nan")},
    {"p": True},
])

def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        KNNClassifier(**kwargs)

def test_initial_state(model):
    assert model.X_train is None
    assert model.y_train is None
    assert model.classes_ is None

def test_fit_returns_self(model, X, y):
    assert model.fit(X, y) is model

def test_fit_saves_training_data(model, X, y):
    model.fit(X, y)
    np.testing.assert_array_equal(model.X_train, X)
    np.testing.assert_array_equal(model.y_train, y)
    np.testing.assert_array_equal(model.classes_, np.array([0, 1]))

@pytest.mark.parametrize("X_invalid", [
    np.array([]),
    np.array([1.0, 2.0]),
])

def test_fit_invalid_X_dimensions(model, X_invalid, y):
    with pytest.raises(ValueError):
        model.fit(X_invalid, y[:len(X_invalid)] if X_invalid.ndim == 1 else y)

def test_fit_empty_X(model):
    with pytest.raises(ValueError):
        model.fit(np.empty((0, 2)), np.array([]))

def test_fit_empty_y(model):
    with pytest.raises(ValueError):
        model.fit(np.array([[1.0, 2.0]]), np.array([]))

def test_fit_mismatched_samples(model):
    with pytest.raises(ValueError):
        model.fit(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0]))

def test_fit_non_numeric_y(model):
    with pytest.raises(ValueError):
        model.fit(np.array([[1.0], [2.0]]), np.array(["a", "b"]))

def test_fit_non_finite_X(model):
    with pytest.raises(ValueError):
        model.fit(np.array([[1.0], [np.nan]]), np.array([0, 1]))

def test_fit_non_finite_y(model):
    with pytest.raises(ValueError):
        model.fit(np.array([[1.0], [2.0]]), np.array([0, np.inf]))

def test_fit_single_class(model):
    with pytest.raises(ValueError):
        model.fit(np.array([[1.0], [2.0]]), np.array([1, 1]))

def test_fit_too_many_neighbors(X, y):
    model = KNNClassifier(n_neighbors=5)
    with pytest.raises(ValueError):
        model.fit(X, y)

def test_predict_proba_not_fitted(model, X):
    with pytest.raises(NotFittedError):
        model.predict_proba(X)

def test_predict_not_fitted(model, X):
    with pytest.raises(NotFittedError):
        model.predict(X)

@pytest.fixture
def fitted_model(model, X, y):
    return model.fit(X, y)

def test_predict_proba_invalid_dimensions(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.predict_proba(np.array([1.0, 2.0]))

def test_predict_proba_empty_X(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.predict_proba(np.empty((0, 2)))

def test_predict_proba_wrong_number_of_features(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.predict_proba(np.array([[1.0, 2.0, 3.0]]))

def test_predict_proba_non_numeric_X(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.predict_proba(np.array([["a", "b"]]))

def test_predict_proba_non_finite_X(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.predict_proba(np.array([[np.nan, 2.0]]))

def test_euclidean_distance(model):
    X_train = np.array([
    [0.0, 0.0],
    [3.0, 4.0],
    [6.0, 8.0]
    ])
    model.X_train = X_train
    right = [0.0, 5.0, 10.0]
    dists = model._compute_distances([0, 0])
    np.testing.assert_allclose(dists, right)

def test_manhattan_distance():
    model = KNNClassifier(metric='manhattan')
    X_train = np.array([
    [0.0, 0.0],
    [3.0, 4.0],
    [6.0, 8.0]
    ])
    model.X_train = X_train
    right = [0.0, 7.0, 14.0]
    dists = model._compute_distances([0, 0])
    np.testing.assert_allclose(dists, right)

def test_minkowski_distance():
    model = KNNClassifier(metric='minkowski', p=3)
    X_train = np.array([
    [0.0, 0.0],
    [3.0, 4.0],
    [6.0, 8.0]
    ])
    model.X_train = X_train
    right = [0.0, 91 ** (1/3), 728 ** (1/3)]
    dists = model._compute_distances([0, 0])
    np.testing.assert_allclose(dists, right)

def test_get_neighbors(model):
    dists = np.array([5.0, 1.0, 8.0, 3.0, 2.0])
    r_ind = [1, 4]
    r_dist = [1.0, 2.0]
    ind, dist = model._get_neighbors(dists)
    np.testing.assert_allclose(dist, r_dist)
    np.testing.assert_allclose(ind, r_ind)

def test_uniform_weights():
    model = KNNClassifier(n_neighbors=3, weights='uniform')
    X_train = np.array([
    [1.0, 0.0],  # класс 0
    [0.0, 1.0],  # класс 0
    [2.0, 0.0],  # класс 1
    [10.0, 10.0] # класс 1 — далеко от тестового объекта
    ])
    y_train = np.array([0, 0, 1, 1])
    X_test = np.array([[0.0, 0.0]])
    model.fit(X_train, y_train)
    res = model.predict_proba(X_test)
    right = [[2/3, 1/3]]
    np.testing.assert_allclose(res, right)

def test_distance_weights():
    model = KNNClassifier(n_neighbors=2, weights='distance')
    X_train = np.array([
    [1.0, 0.0],
    [0.0, 2.0],
    [3.0, 0.0]
    ])
    y_train = np.array([0, 1, 1])
    X_test = np.array([[0.0, 0.0]])
    model.fit(X_train, y_train)
    res = model.predict_proba(X_test)
    right = [[2/3, 1/3]]
    np.testing.assert_allclose(res, right)

def test_zero_distance_neighbors():
    model = KNNClassifier(n_neighbors=3, weights='distance')
    X_train = np.array([
    [0.0, 0.0],
    [0.0, 0.0],
    [1.0, 0.0],
    [2.0, 0.0]
    ])
    y_train = np.array([0, 1, 1, 1])
    X_test = np.array([[0.0, 0.0]])
    model.fit(X_train, y_train)
    res = model.predict_proba(X_test)
    right = [[0.5, 0.5]]
    np.testing.assert_allclose(res, right)

def test_predict_proba_multiclass():
    model = KNNClassifier(n_neighbors=5, weights='uniform')
    X_train = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [2.0, 0.0],
    [0.0, 3.0],
    [4.0, 0.0],
    [10.0, 10.0]
    ])
    y_train = np.array([0, 1, 2, 1, 2, 0])
    X_test = np.array([[0.0, 0.0]])
    model.fit(X_train, y_train)
    res = model.predict_proba(X_test)
    right = [[1/5, 2/5, 2/5]]
    np.testing.assert_allclose(res, right)

def test_predict_tie_breaking():
    model = KNNClassifier(n_neighbors=4, weights='uniform')
    X_train = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [2.0, 0.0],
        [0.0, 2.0]
    ])
    y_train = np.array([0, 0, 1, 1])
    X_test = np.array([[0.0, 0.0]])
    model.fit(X_train, y_train)
    res = model.predict(X_test)
    right = np.array([0])
    np.testing.assert_array_equal(res, right)
