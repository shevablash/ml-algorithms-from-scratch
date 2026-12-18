
import pytest
from normalization import normalize


def test_mean_is_zero():
    data = [1.0, 2.0, 3.0]
    result = normalize(data)

    mean = sum(result) / len(result)

    assert mean == pytest.approx(0.0)


def test_std_is_one():
    data = [1.0, 2.0, 3.0]
    result = normalize(data)

    mean = sum(result) / len(result)
    variance = sum((x - mean) ** 2 for x in result) / len(result)
    std = variance ** 0.5

    assert std == pytest.approx(1.0)


def test_input_is_not_modified():
    data = [1.0, 2.0, 3.0]
    original = data.copy()

    normalize(data)

    assert data == original

def test_empty_list():
    with pytest.raises(ValueError):
        normalize([])

def test_devariation_zero():
    with pytest.raises(ValueError):
        normalize([1.0, 1.0, 1.0])
