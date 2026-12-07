//! Additive single charged-pion access to the maintained polarized decay kernel.

use numpy::{PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::pdg::MASS_PI;
use crate::dispatch::component_major;
use crate::kernels::axial_yields::Probe;
use crate::kernels::polarized_muon::{Daughter, PionDecay};

/// Return one pion's polarized-muon decay densities or bin counts.
///
/// `points` and `pion_energy` use MeV. `product="positron"` returns a
/// single charged-lepton row (e+ for pi+); `"neutrino"` returns nu+antinu
/// flavor rows (e,mu,tau) for either charge. With `binned=false`, densities
/// have units MeV^-1 and omit resting prompt delta functions. With
/// `binned=true`, consecutive points are half-open bin edges and counts
/// include the prompt lines, even for an exactly resting pion.
///
/// # Errors
///
/// `ValueError` for an unknown product, nonfinite or negative points,
/// a pion below its physical mass, or unordered/incomplete bin edges.
#[pyfunction]
fn charged_pion_yields<'py>(
    py: Python<'py>,
    product: &str,
    points: PyReadonlyArray1<'py, f64>,
    binned: bool,
    pion_energy: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if !pion_energy.is_finite() || pion_energy < MASS_PI {
        return Err(PyValueError::new_err(
            "pion_energy must be finite and at least m_pi.",
        ));
    }
    let values = points.as_array();
    if values
        .iter()
        .any(|&value| !value.is_finite() || value < 0.0)
    {
        return Err(PyValueError::new_err(
            "points must be finite and nonnegative.",
        ));
    }
    if binned && (values.len() < 2 || values.windows(2).into_iter().any(|pair| pair[0] >= pair[1]))
    {
        return Err(PyValueError::new_err(
            "bins require at least two strictly increasing edges.",
        ));
    }
    let decay = PionDecay::PDG;
    let response = |daughter, probe| match probe {
        Probe::Density(energy) => decay.dnde(daughter, energy, pion_energy),
        Probe::Bin(low, high) => decay.counts(daughter, low, high, pion_energy),
    };
    let probes = super::probes(&points, binned).into_iter();
    match product {
        "positron" => Ok(component_major(
            py,
            probes.map(|probe| [response(Daughter::ChargedLepton, probe)]),
        )),
        "neutrino" => Ok(component_major(
            py,
            probes.map(|probe| {
                [
                    response(Daughter::ElectronNeutrino, probe),
                    response(Daughter::MuonNeutrino, probe),
                    0.0,
                ]
            }),
        )),
        _ => Err(PyValueError::new_err(
            "product must be positron or neutrino.",
        )),
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(charged_pion_yields, module)?)?;
    Ok(())
}
