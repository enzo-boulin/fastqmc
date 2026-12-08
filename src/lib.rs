mod van_der_corput;

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyMemoryError, PyOverflowError};
use pyo3::prelude::*;
use van_der_corput::{generate, GenerateError};

#[pyfunction(name = "van_der_corput")]
fn generate_van_der_corput<'py>(
    py: Python<'py>,
    n: usize,
    start: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let points = py
        .detach(move || generate(n, start))
        .map_err(|err| match err {
            GenerateError::IndexOverflow => PyOverflowError::new_err("last index exceeds u64::MAX"),
            GenerateError::SizeOverflow => {
                PyOverflowError::new_err("array byte size exceeds isize::MAX")
            }
            GenerateError::Allocation => PyMemoryError::new_err("unable to allocate output array"),
        })?;
    Ok(points.into_pyarray(py))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(generate_van_der_corput, m)?)?;
    Ok(())
}
