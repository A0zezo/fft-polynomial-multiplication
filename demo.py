"""Naive against FFT as the degree grows: agreement, error and time."""
import random
import time

from fftpoly import multiply_fft, multiply_integer, multiply_naive

rng = random.Random(0)
print(f"  {'length':>7} {'naive s':>9} {'fft s':>9} {'speedup':>8} {'max error':>10}")
for length in (16, 64, 256, 1024, 4096):
    a = [rng.randrange(-9, 10) for _ in range(length)]
    b = [rng.randrange(-9, 10) for _ in range(length)]
    start = time.perf_counter()
    expected = multiply_naive(a, b)
    naive_seconds = time.perf_counter() - start
    start = time.perf_counter()
    got = multiply_fft(a, b)
    fft_seconds = time.perf_counter() - start
    error = max(abs(x - y) for x, y in zip(got, expected))
    print(f"  {length:>7} {naive_seconds:>9.4f} {fft_seconds:>9.4f} {naive_seconds / fft_seconds:>7.1f}x {error:>10.2e}")

print()
print("integer coefficients come back exact while they stay small")
a = [rng.randrange(-5, 6) for _ in range(64)]
b = [rng.randrange(-5, 6) for _ in range(64)]
exact = multiply_integer(a, b)
reference = [int(round(value)) for value in multiply_naive(a, b)]
print(f"  length 64 x 64: max coefficient {max(abs(v) for v in exact)}, all exact {exact == reference}")

print()
print("coefficients beyond 2**53 are where the rounding bites")
big_a = [10 ** 15] * 64
big_b = [10 ** 15] * 64
rounded = multiply_integer(big_a, big_b)
exact_big = [int(round(value)) for value in multiply_naive(big_a, big_b)]
wrong = sum(1 for x, y in zip(rounded, exact_big) if x != y)
print(f"  coefficients around 1e15: {wrong} of {len(rounded)} coefficients differ from the exact product")
