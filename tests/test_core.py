import random

import pytest

from fftpoly import multiply_fft, multiply_integer, multiply_naive
from fftpoly.core import _fft


def test_small_product():
    assert multiply_naive([1, 2], [3, 4]) == [3.0, 10.0, 8.0]
    assert multiply_fft([1, 2], [3, 4]) == pytest.approx([3.0, 10.0, 8.0])
    assert multiply_integer([1, 2], [3, 4]) == [3, 10, 8]


def test_matches_naive_on_random_polynomials():
    rng = random.Random(0)
    for _ in range(30):
        a = [rng.randrange(-9, 10) for _ in range(rng.randrange(1, 20))]
        b = [rng.randrange(-9, 10) for _ in range(rng.randrange(1, 20))]
        expected = multiply_naive(a, b)
        got = multiply_fft(a, b)
        assert len(got) == len(expected)
        for left, right in zip(got, expected):
            assert abs(left - right) < 1e-8


def test_integer_rounding_is_exact_for_small_coefficients():
    rng = random.Random(5)
    for _ in range(20):
        a = [rng.randrange(-20, 21) for _ in range(rng.randrange(1, 12))]
        b = [rng.randrange(-20, 21) for _ in range(rng.randrange(1, 12))]
        assert multiply_integer(a, b) == [int(round(value)) for value in multiply_naive(a, b)]


def test_identity_and_zeros():
    assert multiply_fft([5], [7]) == pytest.approx([35.0])
    assert multiply_naive([1, 2, 3], [0, 0]) == [0.0, 0.0, 0.0, 0.0]
    assert multiply_fft([1, 2, 3], [0, 0]) == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert multiply_fft([], [1]) == []
    assert multiply_fft([1], []) == []


def test_padding_to_a_power_of_two():
    # length 5 result needs a transform of 8
    a = [1] * 3
    b = [1] * 3
    assert len(multiply_fft(a, b)) == 5
    assert multiply_fft(a, b) == pytest.approx([1.0, 2.0, 3.0, 2.0, 1.0])


def test_fft_rejects_other_lengths():
    with pytest.raises(ValueError):
        _fft([1, 2, 3])


def test_transform_of_a_constant_is_the_length():
    assert _fft([1, 1, 1, 1]) == pytest.approx([4 + 0j, 0j, 0j, 0j])
