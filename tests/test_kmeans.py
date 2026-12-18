
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from kmeans import KMeans

@pytest.fixture
def X():
    return np.array([
        [1.0, 1.0],
        [1.5, 2.0],
        [2.0, 1.5],
        [8.0, 8.0],
        [8.5, 9.0],
        [9.0, 8.5]
    ])

def test_default_parameters():
    model = KMeans()
    assert model.n_clusters == 3
    assert model.max_iter == 300
    assert model.tol == 1e-4
    assert model.init == 'k-means++'
    assert model.n_init == 10
    assert model.random_state is None
    assert model.cluster_centers_ is None
    assert model.labels_ is None
    assert model.inertia_ is None
    assert model.n_iter_ is None

def test_custom_parameters():
    model = KMeans(
        n_clusters=4,
        max_iter=100,
        tol=0.01,
        init='random',
        n_init=5,
        random_state=42
    )
    assert model.n_clusters == 4
    assert model.max_iter == 100
    assert model.tol == 0.01
    assert model.init == 'random'
    assert model.n_init == 5
    assert model.random_state == 42

@pytest.mark.parametrize("kwargs", [
    {"n_clusters": 0},
    {"n_clusters": -1},
    {"n_clusters": 1.5},
    {"n_clusters": True},
    {"max_iter": 0},
    {"max_iter": -1},
    {"max_iter": 1.5},
    {"max_iter": False},
    {"n_init": 0},
    {"n_init": -1},
    {"n_init": 1.5},
    {"n_init": True},
    {"tol": -1},
    {"tol": np.inf},
    {"tol": -np.inf},
    {"tol": np.nan},
    {"tol": True},
    {"init": "invalid"},
    {"random_state": -1},
    {"random_state": 1.5},
    {"random_state": True}
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        KMeans(**kwargs)

@pytest.mark.parametrize("init", ["random", "k-means++"])
def test_fit_with_both_initializations(X, init):
    model = KMeans(n_clusters=2, init=init, random_state=42)
    result = model.fit(X)
    assert result is model

def test_fit_sets_attributes(X):
    model = KMeans(n_clusters=2, random_state=42)
    model.fit(X)
    assert model.cluster_centers_.shape == (2, 2)
    assert model.labels_.shape == (len(X),)
    assert np.issubdtype(model.labels_.dtype, np.integer)
    assert isinstance(model.inertia_, (float, np.floating))
    assert isinstance(model.n_iter_, (int, np.integer))
    assert model.n_iter_ >= 1
    assert model.n_iter_ <= model.max_iter

def test_fit_labels_are_in_valid_range(X):
    model = KMeans(n_clusters=2, random_state=42)
    model.fit(X)
    assert np.all(model.labels_ >= 0)
    assert np.all(model.labels_ < model.n_clusters)

@pytest.mark.parametrize("X_invalid", [
    np.array([1, 2, 3]),
    np.empty((0, 2)),
    np.empty((3, 0)),
    np.array([["a", "b"], ["c", "d"]]),
    np.array([[1.0, np.nan], [2.0, 3.0]]),
    np.array([[1.0, np.inf], [2.0, 3.0]]),
    np.array([[1.0 + 2.0j, 2.0], [3.0, 4.0]])
])
def test_fit_rejects_invalid_X(X_invalid):
    model = KMeans(n_clusters=2)
    with pytest.raises(ValueError):
        model.fit(X_invalid)

def test_fit_rejects_too_few_samples():
    model = KMeans(n_clusters=3)
    X_small = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        model.fit(X_small)

def test_fit_with_one_cluster(X):
    model = KMeans(n_clusters=1, random_state=42)
    model.fit(X)
    assert model.cluster_centers_.shape == (1, X.shape[1])
    assert np.all(model.labels_ == 0)


def test_fit_with_n_clusters_equal_to_n_samples(X):
    model = KMeans(n_clusters=len(X), random_state=42)
    model.fit(X)
    assert model.cluster_centers_.shape == (len(X), X.shape[1])
    assert model.labels_.shape == (len(X),)

def test_fit_with_max_iter_equal_to_one(X):
    model = KMeans(n_clusters=2, max_iter=1, random_state=42)
    model.fit(X)
    assert model.n_iter_ == 1

def test_fit_with_zero_tolerance(X):
    model = KMeans(n_clusters=2, tol=0, random_state=42)
    model.fit(X)
    assert 1 <= model.n_iter_ <= model.max_iter

def test_fit_with_duplicate_points():
    X_duplicate = np.array([
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0],
        [5.0, 5.0],
        [5.0, 5.0],
        [5.0, 5.0]
    ])
    model = KMeans(n_clusters=3, random_state=42)
    model.fit(X_duplicate)
    assert model.cluster_centers_.shape == (3, 2)
    assert model.labels_.shape == (6,)
    assert np.isfinite(model.inertia_)

def test_fit_can_be_called_twice(X):
    model = KMeans(n_clusters=2, random_state=42)
    model.fit(X)
    first_centers = model.cluster_centers_.copy()
    model.fit(X)
    assert np.array_equal(model.cluster_centers_, first_centers)

def test_predict_before_fit_raises_error():
    model = KMeans(n_clusters=2)
    with pytest.raises(NotFittedError):
        model.predict(np.array([[1.0, 2.0]]))

def test_predict_returns_valid_labels(X):
    model = KMeans(n_clusters=2, random_state=42)
    model.fit(X)
    labels = model.predict(X)
    assert labels.shape == (len(X),)
    assert np.issubdtype(labels.dtype, np.integer)
    assert np.all(labels >= 0)
    assert np.all(labels < model.n_clusters)

def test_predict_accepts_new_data(X):
    model = KMeans(n_clusters=2, random_state=42)
    model.fit(X)
    X_new = np.array([[1.2, 1.3], [8.2, 8.3]])
    labels = model.predict(X_new)
    assert labels.shape == (2,)

@pytest.mark.parametrize("X_invalid", [
    np.array([1, 2, 3]),
    np.empty((0, 2)),
    np.empty((3, 0)),
    np.array([["a", "b"]]),
    np.array([[1.0, np.nan]]),
    np.array([[1.0, np.inf]]),
    np.array([[1.0 + 2.0j, 2.0]])
])

def test_predict_rejects_invalid_X(X, X_invalid):
    model = KMeans(n_clusters=2, random_state=42)
    model.fit(X)
    with pytest.raises(ValueError):
        model.predict(X_invalid)

def test_predict_rejects_wrong_number_of_features(X):
    model = KMeans(n_clusters=2, random_state=42)
    model.fit(X)
    X_wrong = np.array([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError):
        model.predict(X_wrong)

def test_fit_predict_returns_labels(X):
    model = KMeans(n_clusters=2, random_state=42)
    labels = model.fit_predict(X)
    assert np.array_equal(labels, model.labels_)
    assert labels.shape == (len(X),)

@pytest.mark.parametrize("init", ["random", "k-means++"])
def test_same_random_state_gives_same_result(X, init):
    model1 = KMeans(n_clusters=2, init=init, random_state=42)
    model2 = KMeans(n_clusters=2, init=init, random_state=42)
    model1.fit(X)
    model2.fit(X)
    assert np.array_equal(model1.cluster_centers_, model2.cluster_centers_)
    assert np.array_equal(model1.labels_, model2.labels_)
    assert model1.inertia_ == model2.inertia_
    assert model1.n_iter_ == model2.n_iter_

def test_repeated_fit_is_reproducible(X):
    model = KMeans(n_clusters=2, random_state=42)
    model.fit(X)
    first_centers = model.cluster_centers_.copy()
    first_labels = model.labels_.copy()
    model.fit(X)
    assert np.array_equal(model.cluster_centers_, first_centers)
    assert np.array_equal(model.labels_, first_labels)
