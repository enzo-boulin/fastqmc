<img width="1800" height="1200" alt="seconds-vs-points-illustrative" src="https://github.com/user-attachments/assets/5ee64d97-02e2-451c-9eb0-d8929dd54d26" />


# fastqmc

An independent Python library for quasi-Monte Carlo sequences, with a Rust core.
Version 0.1 generates the base-2 Van der Corput sequence. NumPy is the only
Python runtime dependency.

## Mathematics and precision

For an integer n with binary expansion Σ bₖ 2ᵏ, its base-2 radical inverse is
φ₂(n) = Σ bₖ 2⁻⁽ᵏ⁺¹⁾. The first terms are
0, 1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8.

Rust computes `(n.reverse_bits() >> 11) as f64 * 2.0_f64.powi(-53)`
using a precomputed scaling constant. Bit reversal on u64 takes constant time
per term, with no allocation per term. The calculation retains exactly
53 fractional binary digits: each result is a deterministic multiple of 2⁻⁵³
in [0, 1).

For n < 2⁵³, the mathematical value is represented exactly in float64.
For n ≥ 2⁵³, contributions from bits 53 through 63 are discarded without
rounding; the absolute error is strictly less than 2⁻⁵³. Distinct indices can
therefore produce the same value (for example, 0 and 2⁵³). The truncated
sequence repeats with period 2⁵³. This is truncation, rather than rounding
the full radical inverse to the nearest float64 value.

## Local installation

Prerequisites: Rust/Cargo, uv, and a native compiler. Use uv for Python
environment and dependency management; Cargo manages Rust dependencies.

```bash
uv sync --no-dev                 # Library and runtime dependencies
uv sync                         # Adds the development tools
uv run maturin develop --release
uv run pytest
cargo test --locked
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

Cargo.lock and uv.lock are included for reproducible development environments.
`uv sync` also builds the project through Maturin. Before benchmarking,
explicitly run `uv run maturin develop --release` after syncing.

Cargo generates `target/` for build artifacts, caches, and locally built wheels.
It is ignored by Git and can be recreated by building the project.

Rust unit tests live beside the algorithm in `src/van_der_corput.rs`, inside a
`#[cfg(test)]` module, following Rust's standard unit-test convention. Python
tests live in `tests/` and exercise the public API and native bindings.

Ruff handles linting and formatting; ty checks Python types in the package and
tests by default. Both are development dependencies, so library users do not
install them. These checks complement pytest, which verifies runtime behavior.
The API uses `SupportsIndex` annotations
to accept integer-like objects such as NumPy integers. Tests that deliberately
pass invalid arguments use line-specific type-checker suppressions so runtime
validation remains tested without disabling type checking for the test suite.

## API

```python
from fastqmc import van_der_corput

points = van_der_corput(n=1_000_000, start=0, base=2)
```

The function returns a contiguous, one-dimensional NumPy array with dtype
float64. `n=0` returns an empty array. `n`, `start`, and `base` accept integers
and objects implementing `__index__`, including NumPy integers; booleans are
rejected.

- Invalid types raise `TypeError`.
- Negative values or a base other than 2 raise `ValueError`.
- Indices outside u64 or an array byte size exceeding isize raise `OverflowError`.
- Memory reservation failures raise `MemoryError`.

For a nonempty block, the last index is `start + n - 1`; `u64::MAX` is allowed.
Even for an empty block, `start` must fit in u64.

A single native call generates the entire block. The Rust loop releases the
GIL, preallocates a Vec, and transfers ownership to NumPy without copying via
[rust-numpy IntoPyArray](https://docs.rs/numpy/0.27.0/numpy/convert/trait.IntoPyArray.html).
The array is writable, but its Rust buffer cannot be resized in place by NumPy.
The implementation uses no unsafe code, Rayon, or manual SIMD.
Generation takes O(N) time and O(N) memory (8N bytes of output data).
Successful memory reservation does not guarantee physical memory availability
on systems that use memory overcommit.

To limit memory use, process blocks without retaining all of them:

```python
remaining = 100_000_000
start = 0
while remaining:
    count = min(remaining, 1_000_000)
    block = van_der_corput(count, start=start)
    # Consume this block here without accumulating arrays.
    start += count
    remaining -= count
    del block
```

## Benchmarks

```bash
uv sync --group benchmark
uv run maturin develop --release
uv run --group benchmark jupyter lab
uv run --group benchmark ty check benchmarks --no-force-exclude
```

Open `benchmarks/van_der_corput.ipynb`. The notebook includes numerical
checks, library versions, configurable memory and size limits, median timings
across repeated runs, and logarithmic plots. Reference implementations live
in `benchmarks/baselines.py`. SciPy is optional for the main test suite.
The notebook has no prefilled performance results.

The comparison includes naive Python, Python bit reversal, vectorized NumPy,
SciPy Halton, SciPy Sobol, and fastqmc. All methods use power-of-two sample
sizes, with a default maximum of 2²⁰ points. Unscrambled one-dimensional Sobol
produces the same point set as base-2 Van der Corput for these prefixes, in
Gray-code order: `sobol[i] = vdc[i ^ (i >> 1)]`. This relationship is verified
before timing; Halton and Sobol speedups are reported separately. SciPy
generator construction is excluded from both measurements.

## Building a wheel

```bash
uv run maturin build --release --locked
uv venv /tmp/fastqmc-wheel-check
uv pip install --python /tmp/fastqmc-wheel-check/bin/python target/wheels/fastqmc-*.whl
cd /tmp
uv run --no-project --python /tmp/fastqmc-wheel-check/bin/python python -c \
  'from fastqmc import van_der_corput; print(van_der_corput(8))'
```

## Roadmap

Future work includes arbitrary bases, specialized paths for powers of two,
multidimensional Halton, Sobol with direction numbers, scrambling, and
randomized QMC. Rayon and SIMD will be considered based on measurements.
PyPI publication and multiplatform wheels are outside the scope of version 0.1.

## Local validation

Verified on macOS ARM64 with CPython 3.12: a release build, 2 Rust tests,
37 Python tests (including SciPy), Ruff, ty, and formatting checks. The wheel was
built and installed in a clean environment: 34 tests passed, with the SciPy
tests skipped because that optional dependency was not installed. Wheel
metadata declares NumPy as the only runtime dependency.

All notebook cells were also executed in release mode with power-of-two sizes
from 16 to 2²⁰ and 5 repetitions; plots were rendered using the noninteractive Agg
backend. The notebook is kept without outputs so results can be regenerated
on each machine.
