import numpy as np

from retention.core import customer_value, ece, expected_profit, realized_profit


def test_value():
    assert customer_value(100, horizon=12, margin=0.5) == 600


def test_break_even():
    assert np.isclose(expected_profit(20 / (0.3 * 600), 600, 0.3, 20), 0)


def test_profit_only_for_contacted():
    result = realized_profit([1, 1, 0], [1, 0, 1], np.array([600, 600, 600]), 0.3, 20)
    assert np.allclose(result, [160, -20, 0])


def test_ece_perfect():
    assert np.isclose(ece([0, 1], [0.0, 1.0]), 0)
