
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from PCA import PCA


# Constructor

@pytest.mark.parametrize("n_components", [None, 1, 2, 0.8, 1.0])
def test_valid_n_components(n_components):
    model = PCA(n_components=n_components)
    assert model.n_components == n_components


@pytest.mark.parametrize("n_components", [
    0, -1, True, False, 0.0, -0.5, 1.1,
    np.nan, np.inf, -np.inf, "2", [1]
])
def test_invalid_n_components(n_components):
    with pytest.raises(ValueError):
        PCA(n_components=n_components)


def test_default_initialization():
    model = PCA()
    assert model.n_components is None
    assert model.components_ is None
    assert model.mean_ is None
    assert model.explained_variance_ is None
    assert model.explained_variance_ratio_ is None
    assert model.n_components_ is None


# Fit validation

@pytest.mark.parametrize("X", [
    np.array([1, 2, 3]),
    np.array([[[1], [2]]]),
])
def test_fit_rejects_non_2d_input(X):
    with pytest.raises(ValueError):
        PCA().fit(X)


@pytest.mark.parametrize("X", [
    np.empty((0, 2)),
    np.empty((2, 0)),
])
def test_fit_rejects_empty_input(X):
    with pytest.raises(ValueError):
        PCA().fit(X)


def test_fit_rejects_non_numeric_input():
    X = np.array([["a", "b"], ["c", "d"]])
    with pytest.raises(ValueError):
        PCA().fit(X)


@pytest.mark.parametrize("X", [
    np.array([[1.0, np.nan], [2.0, 3.0]]),
    np.array([[1.0, np.inf], [2.0, 3.0]]),
    np.array([[1.0, -np.inf], [2.0, 3.0]]),
])
def test_fit_rejects_non_finite_input(X):
    with pytest.raises(ValueError):
        PCA().fit(X)


def test_fit_rejects_too_many_integer_components():
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 3.0, 4.0],
    ])
    with pytest.raises(ValueError):
        PCA(n_components=3).fit(X)


def test_fit_rejects_zero_total_variance():
    X = np.array([
        [1.0, 2.0],
        [1.0, 2.0],
        [1.0, 2.0],
    ])
    with pytest.raises(ValueError):
        PCA().fit(X)


# Fit behavior

def test_fit_returns_self():
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
        [4.0, 5.0, 7.0],
    ])
    model = PCA()
    assert model.fit(X) is model


@pytest.mark.parametrize(
    "n_components, expected_components",
    [(None, 3), (1, 1), (2, 2)]
)
def test_fit_sets_attributes_for_none_and_integer(
    n_components, expected_components
):
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
        [4.0, 5.0, 7.0],
    ])
    model = PCA(n_components=n_components).fit(X)
    assert model.mean_.shape == (3,)
    assert model.components_.shape == (expected_components, 3)
    assert model.explained_variance_.shape == (expected_components,)
    assert model.explained_variance_ratio_.shape == (expected_components,)
    assert model.n_components_ == expected_components


def test_fit_supports_float_threshold():
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
        [4.0, 5.0, 7.0],
    ])
    model = PCA(n_components=0.8).fit(X)
    assert isinstance(model.n_components_, int)
    assert 1 <= model.n_components_ <= 3
    assert model.components_.shape == (model.n_components_, 3)


# Transform

def test_transform_before_fit_raises_error():
    model = PCA()
    X = np.array([[1.0, 2.0]])
    with pytest.raises(NotFittedError):
        model.transform(X)


@pytest.fixture
def fitted_model():
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
        [4.0, 5.0, 7.0],
    ])
    return PCA(n_components=2).fit(X)


@pytest.mark.parametrize("X", [
    np.array([1, 2, 3]),
    np.array([[[1], [2]]]),
])
def test_transform_rejects_non_2d_input(fitted_model, X):
    with pytest.raises(ValueError):
        fitted_model.transform(X)


@pytest.mark.parametrize("X", [
    np.empty((0, 3)),
    np.empty((2, 0)),
])
def test_transform_rejects_empty_input(fitted_model, X):
    with pytest.raises(ValueError):
        fitted_model.transform(X)


def test_transform_rejects_non_numeric_input(fitted_model):
    X = np.array([["a", "b", "c"]])
    with pytest.raises(ValueError):
        fitted_model.transform(X)


@pytest.mark.parametrize("X", [
    np.array([[1.0, np.nan, 3.0]]),
    np.array([[1.0, np.inf, 3.0]]),
    np.array([[1.0, -np.inf, 3.0]]),
])
def test_transform_rejects_non_finite_input(fitted_model, X):
    with pytest.raises(ValueError):
        fitted_model.transform(X)


def test_transform_rejects_incorrect_number_of_features(fitted_model):
    X = np.array([[1.0, 2.0]])
    with pytest.raises(ValueError):
        fitted_model.transform(X)


def test_transform_output_shape(fitted_model):
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
    ])
    transformed = fitted_model.transform(X)
    assert transformed.shape == (3, 2)


def test_fit_transform_output_shape():
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
        [4.0, 5.0, 7.0],
    ])
    model = PCA(n_components=2)
    transformed = model.fit_transform(X)
    assert transformed.shape == (4, 2)
    assert model.components_.shape == (2, 3)


# Mathematical properties

def test_components_are_orthonormal():
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
        [4.0, 5.0, 7.0],
    ])
    model = PCA().fit(X)
    identity = np.eye(model.n_components_)
    assert np.allclose(model.components_ @ model.components_.T, identity)


def test_explained_variance_matches_projected_variance():
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
        [4.0, 5.0, 7.0],
    ])
    model = PCA().fit(X)
    X_transformed = model.transform(X)
    projected_variance = np.var(X_transformed, axis=0)
    assert np.allclose(model.explained_variance_, projected_variance)


def test_explained_variance_ratio_sums_to_one():
    X = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 3.0, 6.0],
        [4.0, 5.0, 7.0],
    ])
    model = PCA().fit(X)
    assert np.isclose(np.sum(model.explained_variance_ratio_), 1.0)
