//! Python adapters for UV charge and mixing kernels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::kernels::axial_uv::{self, Generation, Matched, NeutralInput, Singlet};

#[pyfunction]
#[pyo3(signature = (generations, singlets, *, hypercharge_basis=None, single_doublet_basis=None))]
fn uv_anomalies(
    generations: [Generation; 3],
    singlets: Vec<Singlet>,
    hypercharge_basis: Option<[f64; 2]>,
    single_doublet_basis: Option<[f64; 3]>,
) -> PyResult<[Option<f64>; 6]> {
    if !generations
        .iter()
        .flatten()
        .chain(singlets.iter().flatten())
        .chain(hypercharge_basis.iter().flatten())
        .chain(single_doublet_basis.iter().flatten())
        .all(|value| value.is_finite())
    {
        return Err(PyValueError::new_err("Gauge charges must be finite."));
    }
    match (hypercharge_basis, single_doublet_basis) {
        (Some([h, bl]), None) => Ok(axial_uv::hypercharge_anomalies(h, bl, &singlets)),
        (None, Some([q, l, h])) => Ok(axial_uv::single_doublet_anomalies(q, l, h, &singlets)),
        (None, None) => Ok(axial_uv::anomalies(&generations, &singlets)),
        _ => Err(PyValueError::new_err(
            "Supply only one analytic charge basis.",
        )),
    }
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
