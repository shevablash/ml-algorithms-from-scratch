import pytest
import numpy as np
from sklearn.exceptions import NotFittedError
from linear_regression import LinearRegression


def test_right_weights_bias():
    X = np.array([
        [1.0], 
        [2.0], 
        [3.0]])
    y = np.array([3.0, 5.0, 7.0])
    model = LinearRegression()
    w = model.fit(X, y).weights
    b = model.bias
    assert w == pytest.approx(2.0)
    assert b == pytest.approx(1.0)


def test_true_prediction():
    X = np.array([
        [1.0], 
        [2.0], 
        [3.0]])
    y = np.array([3.0, 5.0, 7.0])
    model = LinearRegression()
    model.fit(X, y)
    prediction = model.predict(X)
    assert prediction == pytest.approx([3.0, 5.0, 7.0])

def test_1D_X_fit():
    X = np.array([1.0, 2.0, 3.0])
    y = np.array([3.0, 5.0, 7.0])
    model = LinearRegression()
    with pytest.raises(ValueError, match="X must be a 2D array"):
        model.fit(X, y)

def test_2D_y_fit():
    X = np.array([
        [1.0], 
        [2.0], 
        [3.0]])
    y = np.array([
        [1.0, 2.0], 
        [ -2.0, 3.0], 
        [3.0, -4.2]])
    model = LinearRegression()
    with pytest.raises(ValueError, match="y must be a 1D array"):
        model.fit(X, y)

def test_inf_data():
    X = np.array([
        [np.inf], 
        [2.0], 
        [3.0]])
    y = np.array([3.0, 5.0, 7.0])
    model = LinearRegression()
    with pytest.raises(ValueError, match="X and y must contain only finite values"):
        model.fit(X, y)

def test_num_feat():
    X_train = np.array([
        [1.0], 
        [2.0], 
        [3.0]])
    y = np.array([3.0, 5.0, 7.0])
    X_test = np.array([
        [1.0, 2.0], 
        [ -2.0, 3.0], 
        [3.0, -4.2]])
    model = LinearRegression()
    model.fit(X_train, y)
    with pytest.raises(ValueError, match="Incorrect number of features"):
        model.predict(X_test)


def test_empty_X_pred():
    X_train = np.array([
        [1.0], 
        [2.0], 
        [3.0]])
    y = np.array([3.0, 5.0, 7.0])
    X_test = np.empty((0, 1))
    model = LinearRegression()
    model.fit(X_train, y)
    with pytest.raises(ValueError, match="X cannot be empty"):
        model.predict(X_test)

def test_predict_before_fit():
    X = np.array([
        [1.0], 
        [2.0], 
        [3.0]])
    model = LinearRegression()
    with pytest.raises(NotFittedError):
        model.predict(X)
