# fft-polynomial-multiplication

Polynomial multiplication two ways: the schoolbook double loop, and a radix-2 Cooley-Tukey FFT with the
inverse transform dividing by the transform length. A product of two length-n polynomials has length
2n-1, so the transform is padded up to the next power of two, and the rounding error from that complex
arithmetic is measured rather than assumed.

## Layout

```
fftpoly/core.py        multiply_naive, multiply_fft, multiply_integer, the recursive _fft
tests/test_core.py     agreement with the naive product, exact integer rounding, padding, errors
demo.py                timing and error as the degree grows, plus where rounding breaks
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
   length   naive s     fft s  speedup  max error
       16    0.0000    0.0002     0.1x   2.84e-14
       64    0.0002    0.0005     0.4x   1.42e-13
      256    0.0033    0.0024     1.4x   4.55e-13
     1024    0.0560    0.0113     4.9x   9.66e-13
     4096    0.8868    0.0493    18.0x   2.27e-12

integer coefficients come back exact while they stay small
  length 64 x 64: max coefficient 182, all exact True

coefficients beyond 2**53 are where the rounding bites
  coefficients around 1e15: 109 of 127 coefficients differ from the exact product
```

Tests:

```
.......                                                                  [100%]
7 passed in 0.01s
```

## What the numbers say

- The FFT loses to the schoolbook loop for short polynomials (0.1x at length 16, 0.4x at 64), breaks even
  around 256, and wins by 18x at 4096. Recursion and complex exponentials cost more than the saved
  multiplications until the polynomials are long.
- The largest coefficient error grows from 2.8e-14 at length 16 to 2.3e-12 at 4096. Small, but it is the
  reason integer coefficients have to be rounded rather than trusted.
- Rounding is exact while the coefficients stay small: a 64 x 64 product with coefficients up to 182 comes
  back identical to the naive product.
- At coefficients around 1e15, 109 of 127 coefficients differ from the exact product. Doubles carry 53 bits
  of mantissa, so anything above about 9e15 cannot be represented, and the FFT has no way around that.

## Limits

- Complex doubles only. Exact large-integer convolution needs a number-theoretic transform with a prime
  modulus, which this is not.
- The transform is recursive, so the recursion depth is log2(n) and each level allocates new lists. An
  iterative in-place version would be faster and would not hit Python's recursion limit on very large
  inputs.
- Padding to a power of two can nearly double the work for awkward lengths.
- No error bound is computed, only measured in the demo. If you need a guarantee, use exact arithmetic.
