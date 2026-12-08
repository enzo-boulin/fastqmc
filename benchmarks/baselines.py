"""Benchmark references only; not part of fastqmc's public API."""

import numpy as np
import numpy.typing as npt


def python_naive(n: int, start: int = 0) -> list[float]:
    result = []
    for index in range(start, start + n):
        value, weight = 0.0, 0.5
        while index:
            index, digit = divmod(index, 2)
            value += digit * weight
            weight *= 0.5
        result.append(value)
    return result


def python_bits(n: int, start: int = 0) -> list[float]:
    return [
        (int(f"{index:064b}"[::-1], 2) >> 11) * 2.0**-53
        for index in range(start, start + n)
    ]


def numpy_bits(n: int, start: int = 0) -> npt.NDArray[np.float64]:
    values = np.arange(n, dtype=np.uint64)
    values += np.uint64(start)
    # Swap successive groups of bits in each uint64.
    for shift, mask in [
        (1, 0x5555555555555555),
        (2, 0x3333333333333333),
        (4, 0x0F0F0F0F0F0F0F0F),
        (8, 0x00FF00FF00FF00FF),
        (16, 0x0000FFFF0000FFFF),
        (32, 0x00000000FFFFFFFF),
    ]:
        values = ((values >> shift) & np.uint64(mask)) | (
            (values & np.uint64(mask)) << shift
        )
    return (values >> 11).astype(np.float64) * 2.0**-53


def scipy_halton(n: int, start: int = 0) -> npt.NDArray[np.float64]:
    from scipy.stats import qmc

    engine = qmc.Halton(d=1, scramble=False)
    if start:
        engine.fast_forward(start)
    return engine.random(n, workers=1).ravel()


def scipy_sobol(n: int) -> npt.NDArray[np.float64]:
    """Return an unscrambled 1D Sobol prefix with a power-of-two length."""
    from scipy.stats import qmc

    if n < 1 or n & (n - 1):
        raise ValueError("Sobol benchmark sizes must be positive powers of two")
    engine = qmc.Sobol(d=1, scramble=False, bits=53)
    return engine.random_base2(n.bit_length() - 1).ravel()
