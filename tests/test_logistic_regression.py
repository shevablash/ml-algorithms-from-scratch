import numpy as np
import pytest
from logistic_regression import LogisticRegression
from sklearn.exceptions import NotFittedError


# ==========================================
# Helpers
# ==========================================

def make_dataset():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    return X, y


def make_fitted_model():
    X, y = make_dataset()
    model = LogisticRegression(
        learning_rate=0.1,
        n_epochs=200,
        batch_size=4,
        shuffle=False,
        random_state=42
    )
    model.fit(X, y)
    return model


def make_model_with_known_parameters():
    """Создаёт обученную модель с заранее известными параметрами."""
    model = LogisticRegression()
    model.weights = np.array([1.0])
    model.bias = 0.0
    model.n_features = 1
    return model


# ==========================================
# 1. Constructor
# ==========================================

def test_default_parameters():
    model = LogisticRegression()
    assert model.learning_rate == 0.01
    assert model.n_epochs == 1000
    assert model.batch_size == 32
    assert model.shuffle is True
    assert model.random_state is None
    assert model.weights is None
    assert model.bias is None
    assert model.n_features is None


def test_custom_parameters():
    model = LogisticRegression(
        learning_rate=0.1,
        n_epochs=500,
        batch_size=64,
        shuffle=False,
        random_state=42
    )
    assert model.learning_rate == 0.1
    assert model.n_epochs == 500
    assert model.batch_size == 64
    assert model.shuffle is False
    assert model.random_state == 42


@pytest.mark.parametrize(
    "learning_rate",
    [0, -1, float("inf"), float("nan"), True]
)
def test_invalid_learning_rate(learning_rate):
    with pytest.raises(ValueError):
        LogisticRegression(learning_rate=learning_rate)


@pytest.mark.parametrize(
    "n_epochs",
    [0, -1, True, 2.5]
)
def test_invalid_n_epochs(n_epochs):
    with pytest.raises(ValueError):
        LogisticRegression(n_epochs=n_epochs)


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, True, 2.5]
)
def test_invalid_batch_size(batch_size):
    with pytest.raises(ValueError):
        LogisticRegression(batch_size=batch_size)


@pytest.mark.parametrize(
    "shuffle",
    [0, 1, "True", None]
)
def test_invalid_shuffle(shuffle):
    with pytest.raises(ValueError):
        LogisticRegression(shuffle=shuffle)


@pytest.mark.parametrize(
    "random_state",
    [True, 1.5, "42"]
)
def test_invalid_random_state(random_state):
    with pytest.raises(ValueError):
        LogisticRegression(random_state=random_state)


# ==========================================
# 2. Fit input validation
# ==========================================

@pytest.mark.parametrize(
    "X, y",
    [
        (np.array([1, 2, 3]), np.array([0, 1, 0])),
        (np.array([[1], [2]]), np.array([[0], [1]])),
        (np.empty((0, 2)), np.array([])),
        (np.empty((3, 0)), np.array([0, 1, 0])),
        (np.array([[1], [2]]), np.array([0])),
        (np.array([[1], [np.nan]]), np.array([0, 1])),
        (np.array([[1], [np.inf]]), np.array([0, 1])),
        (np.array([[1], [2]]), np.array([0, np.nan])),
        (np.array([[1], [2]]), np.array([0, np.inf])),
    ]
)
def test_fit_invalid_input(X, y):
    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.fit(X, y)


@pytest.mark.parametrize(
    "y",
    [
        np.array([0, 1, 2]),
        np.array([-1, 0, 1]),
        np.array([0, 0, 0]),
        np.array([1, 1, 1]),
    ]
)
def test_fit_invalid_labels(y):
    X = np.array([[1], [2], [3]])
    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.fit(X, y)


def test_fit_accepts_boolean_labels():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([False, False, True, True])
    model = LogisticRegression()
    result = model.fit(X, y)
    assert result is model
    assert model.weights is not None
    assert model.bias is not None


# ==========================================
# 3. Fit behavior
# ==========================================

def test_fit_returns_self():
    X, y = make_dataset()
    model = LogisticRegression()
    result = model.fit(X, y)
    assert result is model


def test_fit_sets_model_parameters():
    X, y = make_dataset()
    model = LogisticRegression()
    model.fit(X, y)
    assert model.weights is not None
    assert model.bias is not None
    assert model.n_features == X.shape[1]


def test_fit_parameter_shapes():
    X, y = make_dataset()
    model = LogisticRegression()
    model.fit(X, y)
    assert model.weights.shape == (X.shape[1],)
    assert np.isscalar(model.bias)
    assert model.n_features == X.shape[1]


def test_fit_parameters_are_finite():
    model = make_fitted_model()
    assert np.isfinite(model.weights).all()
    assert np.isfinite(model.bias)


def test_refit_reinitializes_model():
    X1, y1 = make_dataset()
    X2 = np.array([[-3.0], [-1.0], [1.0], [3.0]])
    y2 = np.array([1, 1, 0, 0])

    model = LogisticRegression(
        learning_rate=0.1,
        n_epochs=100,
        batch_size=4,
        shuffle=True,
        random_state=42
    )
    model.fit(X1, y1)
    model.fit(X2, y2)
    fresh_model = LogisticRegression(
        learning_rate=0.1,
        n_epochs=100,
        batch_size=4,
        shuffle=True,
        random_state=42
    )
    fresh_model.fit(X2, y2)
    assert np.allclose(model.weights, fresh_model.weights)
    assert model.bias == pytest.approx(fresh_model.bias)


# ==========================================
# 4. Mini-batch gradient descent
# ==========================================

def test_fit_with_incomplete_last_batch():
    X = np.array([[-2.0], [-1.0], [0.5], [1.0], [2.0]])
    y = np.array([0, 0, 0, 1, 1])
    model = LogisticRegression(batch_size=2, n_epochs=10)
    model.fit(X, y)
    assert model.weights is not None
    assert np.isfinite(model.weights).all()


def test_fit_batch_size_larger_than_dataset():
    X, y = make_dataset()
    model = LogisticRegression(batch_size=10, n_epochs=10)
    model.fit(X, y)
    assert model.weights is not None
    assert np.isfinite(model.weights).all()


def test_fit_batch_size_one():
    X, y = make_dataset()
    model = LogisticRegression(batch_size=1, n_epochs=10)
    model.fit(X, y)
    assert model.weights is not None
    assert np.isfinite(model.weights).all()


def test_shuffle_false():
    X, y = make_dataset()
    model = LogisticRegression(shuffle=False)
    model.fit(X, y)
    assert model.shuffle is False
    assert np.isfinite(model.weights).all()


def test_reproducibility_with_random_state():
    X, y = make_dataset()
    model1 = LogisticRegression(random_state=42)
    model2 = LogisticRegression(random_state=42)
    model1.fit(X, y)
    model2.fit(X, y)
    assert np.allclose(model1.weights, model2.weights)
    assert model1.bias == pytest.approx(model2.bias)


def test_reproducibility_without_shuffle():
    X, y = make_dataset()
    model1 = LogisticRegression(shuffle=False, random_state=42)
    model2 = LogisticRegression(shuffle=False, random_state=99)
    model1.fit(X, y)
    model2.fit(X, y)
    assert np.allclose(model1.weights, model2.weights)
    assert model1.bias == pytest.approx(model2.bias)


# ==========================================
# 5. predict_proba
# ==========================================

def test_predict_proba_shape():
    model = make_fitted_model()
    X, _ = make_dataset()
    proba = model.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)


def test_predict_proba_range():
    model = make_fitted_model()
    X, _ = make_dataset()
    proba = model.predict_proba(X)
    assert np.all(proba >= 0)
    assert np.all(proba <= 1)


def test_predict_proba_rows_sum_to_one():
    model = make_fitted_model()
    X, _ = make_dataset()
    proba = model.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_predict_proba_finite_values():
    model = make_fitted_model()
    X, _ = make_dataset()
    proba = model.predict_proba(X)
    assert np.isfinite(proba).all()


def test_predict_proba_column_order():
    model = make_fitted_model()
    X, _ = make_dataset()
    proba = model.predict_proba(X)
    assert np.allclose(proba[:, 0], 1 - proba[:, 1])


def test_predict_proba_single_sample():
    model = make_fitted_model()
    X = np.array([[1.0]])
    proba = model.predict_proba(X)
    assert proba.shape == (1, 2)


def test_predict_proba_multiple_samples():
    model = make_fitted_model()
    X = np.array([[-2.0], [0.0], [2.0]])
    proba = model.predict_proba(X)
    assert proba.shape == (3, 2)


def test_predict_proba_before_fit():
    model = LogisticRegression()
    with pytest.raises(NotFittedError):
        model.predict_proba(np.array([[1.0]]))


def test_predict_proba_numerical_stability():
    model = make_model_with_known_parameters()
    X = np.array([[-1000.0], [1000.0]])
    proba = model.predict_proba(X)
    assert np.isfinite(proba).all()
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert proba[0, 1] == pytest.approx(0.0)
    assert proba[1, 1] == pytest.approx(1.0)


# ==========================================
# 6. predict
# ==========================================

def test_predict_shape():
    model = make_fitted_model()
    X, _ = make_dataset()
    predictions = model.predict(X)
    assert predictions.shape == (X.shape[0],)


def test_predict_binary_values():
    model = make_fitted_model()
    X, _ = make_dataset()
    predictions = model.predict(X)
    assert np.isin(predictions, [0, 1]).all()


def test_predict_integer_dtype():
    model = make_fitted_model()
    X, _ = make_dataset()
    predictions = model.predict(X)
    assert np.issubdtype(predictions.dtype, np.integer)


def test_predict_default_threshold():
    model = make_fitted_model()
    X, _ = make_dataset()
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]
    assert np.array_equal(predictions, (probabilities >= 0.5).astype(int))


def test_predict_custom_threshold():
    model = make_fitted_model()
    X, _ = make_dataset()
    threshold = 0.7
    predictions = model.predict(X, threshold=threshold)
    probabilities = model.predict_proba(X)[:, 1]
    assert np.array_equal(
        predictions,
        (probabilities >= threshold).astype(int)
    )


def test_predict_threshold_equality():
    model = make_model_with_known_parameters()
    X = np.array([[0.0]])
    prediction = model.predict(X, threshold=0.5)
    assert prediction[0] == 1


@pytest.mark.parametrize(
    "threshold",
    [
        -0.1,
        1.1,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        "0.5",
    ]
)
def test_predict_invalid_threshold(threshold):
    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.predict(np.array([[1.0]]), threshold=threshold)


def test_predict_threshold_boundaries():
    model = make_model_with_known_parameters()
    X = np.array([[-1.0], [1.0]])
    predictions_at_zero = model.predict(X, threshold=0)
    predictions_at_one = model.predict(X, threshold=1)
    assert np.array_equal(predictions_at_zero, np.array([1, 1]))
    assert np.array_equal(predictions_at_one, np.array([0, 0]))


def test_predict_before_fit():
    model = LogisticRegression()
    with pytest.raises(NotFittedError):
        model.predict(np.array([[1.0]]))


# ==========================================
# 7. Mathematical properties
# ==========================================

def test_higher_positive_feature_increases_probability():
    model = make_model_with_known_parameters()
    X_1 = np.array([[1.0]])
    X_2 = np.array([[2.0]])
    p_1 = model.predict_proba(X_1)[0, 1]
    p_2 = model.predict_proba(X_2)[0, 1]
    assert p_2 > p_1


def test_identical_samples_have_identical_probabilities():
    model = make_fitted_model()
    X = np.array([[1.0], [1.0]])
    proba = model.predict_proba(X)
    assert np.allclose(proba[0], proba[1])


def test_higher_threshold_does_not_increase_positive_predictions():
    model = make_model_with_known_parameters()
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    predictions_low = model.predict(X, threshold=0.3)
    predictions_high = model.predict(X, threshold=0.7)
    assert predictions_low.sum() >= predictions_high.sum()


def test_predict_matches_predict_proba():
    model = make_fitted_model()
    X, _ = make_dataset()
    threshold = 0.6
    predictions = model.predict(X, threshold=threshold)
    probabilities = model.predict_proba(X)[:, 1]
    expected = (probabilities >= threshold).astype(int)
    assert np.array_equal(predictions, expected)
