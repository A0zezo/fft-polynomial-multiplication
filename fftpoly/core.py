"""Polynomial multiplication: the O(n^2) schoolbook product against a radix-2 Cooley-Tukey FFT.

A product of two polynomials of length n has length 2n-1, so the FFT needs a power-of-two transform
length of at least that. The transform is recursive and uses complex exponentials from `cmath`; the
inverse transform divides by the transform length at the end, which is where the rounding error that
makes integer coefficients come back as 3.9999999999 is born.
"""
from __future__ import annotations

import cmath
import math


def multiply_naive(a, b):
    if not a or not b:
        return []
    out = [0.0] * (len(a) + len(b) - 1)
    for i, left in enumerate(a):
        if left == 0:
            continue
        for j, right in enumerate(b):
            out[i + j] += left * right
    return out


def _fft(values, inverse: bool = False):
    size = len(values)
    if size & (size - 1):
        raise ValueError("transform length must be a power of two")
    if size == 1:
        return [complex(values[0])]
    even = _fft(values[0::2], inverse)
    odd = _fft(values[1::2], inverse)
    sign = -1.0 if inverse else 1.0
    result = [0j] * size
    for k in range(size // 2):
        twiddle = cmath.exp(1j * sign * 2 * math.pi * k / size)
        term = twiddle * odd[k]
        result[k] = even[k] + term
        result[k + size // 2] = even[k] - term
    return result


def multiply_fft(a, b):
    """Complex coefficients of the product, length len(a) + len(b) - 1."""
    if not a or not b:
        return []
    needed = len(a) + len(b) - 1
    size = 1
    while size < needed:
        size *= 2
    left = _fft([complex(value) for value in a] + [0j] * (size - len(a)))
    right = _fft([complex(value) for value in b] + [0j] * (size - len(b)))
    product = _fft([x * y for x, y in zip(left, right)], inverse=True)
    return [value.real / size for value in product[:needed]]


def multiply_integer(a, b):
    """Round the FFT result to integers, which is exact while the coefficients stay small."""
    return [int(round(value)) for value in multiply_fft(a, b)]
