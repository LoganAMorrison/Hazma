//! Checked batch bindings for on-shell mediator-pair production.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::kernels::axial_pairs::MediatorPair;
use crate::kernels::axial_yields::neutral_pion_gamma_photons;

/// `(m, g_V^χ, g_A^χ, M)`, with masses in MeV. On-shell t/u production
/// has no mediator propagator and consequently no width parameter.
type Dark = (f64, f64, f64, f64);

fn pair((mass, vector, axial, mediator): Dark) -> PyResult<MediatorPair> {
    MediatorPair::new(mass, mediator, vector, axial).map_err(PyValueError::new_err)
}

/// Return the exact simplified t/u `σ v_Møller` per pair in MeV⁻².
///
/// `energies` is a one-dimensional float64 batch in MeV; `dark` is
/// `(m, g_V^χ, g_A^χ, M)`. The identical-boson factor is included;
/// population factors, cascade multiplicities and scalar exchange are not.
/// Closed channels return zero. Invalid parameters or a failed angular
/// integral raise `ValueError`; no partial batch is returned.
#[pyfunction]
fn mediator_pair_sigma_v<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<'py, f64>,
    dark: Dark,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let pair = pair(dark)?;
    let values = energies
        .as_array()
        .iter()
        .map(|&energy| pair.sigma_v(energy).map_err(PyValueError::new_err))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(values.into_pyarray(py))
}

/// Return `(Fplus, Fzero, Fminus)` for either mediator at `q=2m`, or
/// `None` if the threshold channel is closed or both couplings vanish.
///
/// `dark` is `(m, g_V^χ, g_A^χ, M)`, with masses in MeV. Invalid inputs
/// raise `ValueError`. Using this density away from threshold requires
/// `v_Møller << r` and `v_Møller² << 1-r`, where `r=M²/m²`.
/// The caller must guard that approximation before producing spectra.
#[pyfunction]
fn mediator_pair_threshold_helicities(dark: Dark) -> PyResult<Option<(f64, f64, f64)>> {
    Ok(pair(dark)?
        .threshold_helicities()
        .map(|helicities| (helicities.plus, helicities.zero, helicities.minus)))
}

/// Return the neutral-pion gamma-gamma continuum of a `π⁰γ` final state.
/// Points and invariant energy are in MeV; binned values are photon counts,
/// otherwise densities in MeV⁻¹. The caller supplies validated inputs.
#[pyfunction]
fn radiative_pion_photons<'py>(
    py: Python<'py>,
    points: PyReadonlyArray1<'py, f64>,
    binned: bool,
    e_cm: f64,
) -> Bound<'py, PyArray1<f64>> {
    super::probes(&points, binned)
        .into_iter()
        .map(|probe| neutral_pion_gamma_photons(probe, e_cm))
        .collect::<Vec<_>>()
        .into_pyarray(py)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(radiative_pion_photons, module)?)?;
    module.add_function(wrap_pyfunction!(mediator_pair_sigma_v, module)?)?;
    module.add_function(wrap_pyfunction!(
        mediator_pair_threshold_helicities,
        module
    )?)?;
    Ok(())
}
