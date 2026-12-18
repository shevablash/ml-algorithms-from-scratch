
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from forest import RandomForestClassifier
from tree import DecisionTreeClassifier
from unittest.mock import patch

# Constructor validation
@pytest.mark.parametrize("kwargs", [
    {"n_estimators": 0},
    {"n_estimators": -1},
    {"n_estimators": 1.5},
    {"n_estimators": True},
    {"criterion": "invalid"},
    {"max_depth": 0},
    {"max_depth": -1},
    {"min_samples_split": 1},
    {"min_samples_split": True},
    {"min_samples_leaf": 0},
    {"min_samples_leaf": False},
    {"max_features": 0},
    {"max_features": -1},
    {"max_features": True},
    {"max_features": "invalid"},
    {"bootstrap": 1},
    {"oob_score": 1},
    {"bootstrap": False, "oob_score": True},
    {"random_state": -1},
    {"random_state": 1.5},
    {"random_state": True},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        RandomForestClassifier(**kwargs)


def test_valid_parameters():
    model = RandomForestClassifier(
        n_estimators=10,
        criterion="entropy",
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="log2",
        bootstrap=True,
        oob_score=True,
        random_state=42,
    )
    assert model.n_estimators == 10
    assert model.random_state == 42


# Fit validation
@pytest.fixture
def valid_data():
    X = np.array([[0, 1], [1, 0], [2, 1], [3, 0]])
    y = np.array([0, 0, 1, 1])
    return X, y


@pytest.mark.parametrize("X, y", [
    (np.array([1, 2]), np.array([0, 1])),
    (np.empty((4, 0)), np.array([0, 1, 0, 1])),
    (np.empty((0, 2)), np.array([])),
    (np.ones((4, 2)), np.array([0, 1])),
    (np.array([[1, np.nan], [2, 3]]), np.array([0, 1])),
    (np.array([[1, np.inf], [2, 3]]), np.array([0, 1])),
    (np.array([[1, 2], [3, 4]]), np.array([0, np.nan])),
    (np.array([[1, 2], [3, 4]]), np.array([0, np.inf])),
    (np.array([["a"], ["b"]]), np.array([0, 1])),
    (np.array([[1], [2]]), np.array(["a", "b"])),
    (np.array([[True], [False]]), np.array([0, 1])),
    (np.array([[1], [2]]), np.array([True, False])),
])
def test_fit_invalid_data(X, y):
    model = RandomForestClassifier()
    with pytest.raises(ValueError):
        model.fit(X, y)


def test_fit_max_features_exceeds_input(valid_data):
    X, y = valid_data
    model = RandomForestClassifier(max_features=3)
    with pytest.raises(ValueError):
        model.fit(X, y)


# Predict validation
def test_predict_before_fit():
    model = RandomForestClassifier()
    with pytest.raises(NotFittedError):
        model.predict(np.array([[1, 2]]))


def test_predict_invalid_input(valid_data):
    X, y = valid_data
    model = RandomForestClassifier(random_state=42).fit(X, y)
    invalid_inputs = [
        np.array([1, 2]),
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.ones((2, 3)),
        np.array([["a"], ["b"]]),
        np.array([[np.nan, 1]]),
        np.array([[np.inf, 1]]),
        np.array([[True, False]]),
    ]
    for X_invalid in invalid_inputs:
        with pytest.raises(ValueError):
            model.predict(X_invalid)


# Basic functionality
def test_fit_returns_self(valid_data):
    X, y = valid_data
    model = RandomForestClassifier(n_estimators=5)
    assert model.fit(X, y) is model


def test_fit_attributes(valid_data):
    X, y = valid_data
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)
    assert len(model.estimators_) == 5
    np.testing.assert_array_equal(model.classes_, np.array([0, 1]))
    assert model.n_features_in_ == 2
    assert model.oob_score_ is None


def test_predict_output_shape(valid_data):
    X, y = valid_data
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)
    predictions = model.predict(X)
    assert predictions.shape == (len(X),)


def test_predict_output_classes(valid_data):
    X, y = valid_data
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)
    predictions = model.predict(X)
    assert np.all(np.isin(predictions, model.classes_))


# Reproducibility
def test_random_state_reproducibility(valid_data):
    X, y = valid_data
    model1 = RandomForestClassifier(n_estimators=10, random_state=42)
    model2 = RandomForestClassifier(n_estimators=10, random_state=42)
    model1.fit(X, y)
    model2.fit(X, y)
    np.testing.assert_array_equal(
        model1.predict(X),
        model2.predict(X)
    )

def test_bootstrap_false_uses_full_dataset():
    X = np.array([[0], [1], [2], [3], [4], [5]])
    y = np.array([0, 0, 0, 1, 1, 1])
    received_data = []
    original_fit = DecisionTreeClassifier.fit
    def track_fit(tree, X_train, y_train):
        received_data.append((X_train.copy(), y_train.copy()))
        return original_fit(tree, X_train, y_train)
    model = RandomForestClassifier(
        n_estimators=5,
        bootstrap=False,
        random_state=42,
    )
    with patch.object(DecisionTreeClassifier, "fit", track_fit):
        model.fit(X, y)
    assert len(received_data) == 5
    for X_train, y_train in received_data:
        np.testing.assert_array_equal(X_train, X)
        np.testing.assert_array_equal(y_train, y)
