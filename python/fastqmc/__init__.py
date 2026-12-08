"""Low-discrepancy sequences computed in Rust."""

import operator
import sys
from typing import SupportsIndex

import numpy as np
import numpy.typing as npt

from . import _core

__all__ = ["van_der_corput"]
__version__ = "0.1.0"


def _integer(value: SupportsIndex, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


def van_der_corput(
    n: SupportsIndex, *, start: SupportsIndex = 0, base: SupportsIndex = 2
) -> npt.NDArray[np.float64]:
    """Return n base-2 terms starting at start, truncated to 53 fractional bits.

    Integer-like inputs are accepted; booleans are rejected. Negative inputs
    raise ValueError, unsupported bases raise ValueError, and size/index
    overflow raises OverflowError. Allocation failures raise MemoryError.
    """
    n = _integer(n, "n")
    start = _integer(start, "start")
    base = _integer(base, "base")
    if base != 2:
        raise ValueError("only base 2 is supported")
    if n < 0 or start < 0:
        raise ValueError("n and start must be nonnegative")
    if start > 2**64 - 1 or (n and start + n - 1 > 2**64 - 1):
        raise OverflowError("indices must fit in u64")
    if n > sys.maxsize // 8:
        raise OverflowError("array byte size exceeds isize::MAX")
    return _core.van_der_corput(n, start)
