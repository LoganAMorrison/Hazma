//! Python adapters for UV charge and mixing kernels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::kernels::axial_uv::{self, Generation, Matched, NeutralInput, Singlet};

#[pyfunction]
fn uv_anomalies(generations: [Generation; 3], singlets: Vec<Singlet>) -> [Option<f64>; 6] {
    axial_uv::anomalies(&generations, &singlets)
}

#[pyfunction]
fn uv_from_vector_axial(vector: [f64; 4], axial: [f64; 4]) -> PyResult<Generation> {
    axial_uv::from_vector_axial(vector, axial).ok_or_else(|| {
        PyValueError::new_err(
            "The members of each electroweak doublet must have the same left charge.",
        )
    })
}

#[pyfunction]
fn uv_single_doublet_charges(z_q: f64, z_l: f64, z_h: f64) -> Generation {
    axial_uv::single_doublet(z_q, z_l, z_h)
}

#[pyfunction]
fn uv_hypercharge_charges(z_h: f64, z_bl: f64) -> Generation {
    axial_uv::hypercharge_aligned(z_h, z_bl)
}

#[pyfunction]
fn uv_match_neutral(
    generations: [Generation; 3],
    dark: Singlet,
    inputs: (f64, f64, f64, f64),
    electroweak: (f64, f64, f64),
    single_doublet: bool,
) -> Matched {
    let (gauge_coupling, epsilon, doublet_average, mediator_mass) = inputs;
    let (z_mass, alpha_em, sw2) = electroweak;
    let input = NeutralInput {
        gauge_coupling,
        epsilon,
        doublet_average,
        mediator_mass,
        z_mass,
        alpha_em,
        sw2,
        single_doublet,
    };
    axial_uv::match_neutral(input, generations, dark)
}

#[pyfunction]
fn uv_h1h2s_bounds(
    mediator_mass: f64,
    quark_axial: f64,
    dark_axial: f64,
    vev: f64,
) -> (f64, f64, bool) {
    axial_uv::h1h2s_bounds(mediator_mass, quark_axial, dark_axial, vev)
}

#[pyfunction]
fn uv_singlet_charges(vector: f64, axial: f64, gauge_coupling: f64) -> Singlet {
    axial_uv::singlet_charges(vector, axial, gauge_coupling)
}

#[pyfunction]
fn uv_secluded_mixing(
    mass: f64,
    coupling: f64,
    electromagnetism: (f64, f64, f64),
) -> PyResult<(f64, [[f64; 7]; 3])> {
    let (muon, tau, alpha) = electromagnetism;
    axial_uv::secluded_couplings(mass, coupling, muon, tau, alpha).ok_or_else(|| {
        PyValueError::new_err("The below-dimuon kinetic-mixing integral failed to converge.")
    })
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(uv_anomalies, module)?)?;
    module.add_function(wrap_pyfunction!(uv_from_vector_axial, module)?)?;
    module.add_function(wrap_pyfunction!(uv_single_doublet_charges, module)?)?;
    module.add_function(wrap_pyfunction!(uv_hypercharge_charges, module)?)?;
    module.add_function(wrap_pyfunction!(uv_match_neutral, module)?)?;
    module.add_function(wrap_pyfunction!(uv_h1h2s_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(uv_singlet_charges, module)?)?;
    module.add_function(wrap_pyfunction!(uv_secluded_mixing, module)?)?;
    Ok(())
}
