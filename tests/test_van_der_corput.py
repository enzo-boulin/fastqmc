import sys

import numpy as np
import pytest
from fastqmc import van_der_corput


def reference(index: int) -> float:
    return sum(((index >> bit) & 1) * 2.0 ** (-bit - 1) for bit in range(53))


def test_known() -> None:
    np.testing.assert_array_equal(
        van_der_corput(8), [0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]
    )


@pytest.mark.parametrize("start", [0, 37, 2**53 - 4, 2**64 - 8])
def test_reference_and_layout(start: int) -> None:
    actual = van_der_corput(8, start=start)
    np.testing.assert_array_equal(actual, [reference(start + i) for i in range(8)])
    assert actual.shape == (8,)
    assert actual.dtype == np.float64
    assert actual.flags.c_contiguous
    assert np.all((actual >= 0) & (actual < 1))
    np.testing.assert_array_equal(actual, van_der_corput(8, start=start))


def test_blocks() -> None:
    np.testing.assert_array_equal(
        np.concatenate([van_der_corput(13, start=7), van_der_corput(19, start=20)]),
        van_der_corput(32, start=7),
    )


def test_empty() -> None:
    result = van_der_corput(0, start=2**64 - 1)
    assert result.shape == (0,)
    assert result.dtype == np.float64
    assert result.flags.c_contiguous


def test_truncation() -> None:
    assert van_der_corput(1, start=2**53)[0] == 0
    assert van_der_corput(1, start=2**64 - 1)[0] == 1 - 2**-53


@pytest.mark.parametrize("name", ["n", "start", "base"])
@pytest.mark.parametrize("value", [True, np.bool_(False), 1.5, "2", None])
def test_invalid_types(name: str, value: object) -> None:
    args: dict[str, object] = {"n": 1, "start": 0, "base": 2}
    args[name] = value
    with pytest.raises(TypeError):
        # Deliberately pass invalid types to exercise runtime validation.
        van_der_corput(**args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "args", [{"n": -1}, {"n": 1, "start": -1}, {"n": 1, "base": 3}]
)
def test_invalid_values(args: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        van_der_corput(**args)


@pytest.mark.parametrize(
    "args",
    [
        {"n": 2, "start": 2**64 - 1},
        {"n": 0, "start": 2**64},
        {"n": sys.maxsize // 8 + 1},
        {"n": 2**100},
    ],
)
def test_overflow(args: dict[str, int]) -> None:
    with pytest.raises(OverflowError):
        van_der_corput(**args)


def test_numpy_integer() -> None:
    np.testing.assert_array_equal(van_der_corput(np.int64(4)), van_der_corput(4))


def test_scipy_optional() -> None:
    qmc = pytest.importorskip("scipy.stats.qmc")
    engine = qmc.Halton(d=1, scramble=False)
    engine.fast_forward(17)
    np.testing.assert_array_equal(
        van_der_corput(1000, start=17), engine.random(1000, workers=1).ravel()
    )


@pytest.mark.parametrize("n", [8, 1024])
def test_scipy_sobol_gray_order_optional(n: int) -> None:
    qmc = pytest.importorskip("scipy.stats.qmc")
    indices = np.arange(n, dtype=np.uint64)
    gray_indices = indices ^ (indices >> 1)
    sobol = qmc.Sobol(d=1, scramble=False, bits=53)
    np.testing.assert_array_equal(
        sobol.random_base2(n.bit_length() - 1).ravel(),
        van_der_corput(n)[gray_indices],
    )


def test_native_guards() -> None:
    from fastqmc import _core

    with pytest.raises(OverflowError):
        _core.van_der_corput(2, 2**64 - 1)
    with pytest.raises(OverflowError):
        _core.van_der_corput(sys.maxsize // 8 + 1, 0)


def test_owned_buffer_lifetime() -> None:
    import gc

    points = van_der_corput(64)
    view = points[::2]
    expected = view.copy()
    del points
    gc.collect()
    np.testing.assert_array_equal(view, expected)
    view[0] = 0.25
    assert view[0] == 0.25


def test_keyword_only_parameters() -> None:
    with pytest.raises(TypeError):
        # Deliberately violate the signature to verify keyword-only enforcement.
        van_der_corput(4, 0, 2)  # type: ignore[call-arg, ty:too-many-positional-arguments]
