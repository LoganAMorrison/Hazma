//! `hazma._core.axial` — axial current kernels.
//!
//! Registration only: the math is in [`crate::kernels::axial_tensors`],
//! [`crate::kernels::axial_three_pi`] and [`crate::kernels::axial_poles`],
//! and the batch layout in
//! [`crate::dispatch::components`]. The callers are the private wrappers in
//! `hazma/form_factors/axial/` and `hazma/axial_vector_mediator/`, which
//! validate, broadcast and reshape inputs as needed. Each entry point takes a
//! flat batch and returns one value, or one `(components, N)` array, per
//! sample. The hadronic adapters select the two- and three-body kernels
//! for each final state.

use std::sync::OnceLock;

use num_complex::Complex64;
use numpy::PyUntypedArrayMethods;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::pdg::{MASS_K, MASS_K0, MASS_PI, MASS_PI0};
use crate::dispatch::{component_major, components};
use crate::kernels::axial_channels::{TwoBody, VECTOR_POLES, VectorCurrent};
use crate::kernels::axial_hadronic_three_body as three_body;
use crate::kernels::axial_poles::{self, InvisibleCut, MesonBlock, Triangles};
use crate::kernels::axial_tensors::{self, ProjectionError};
use crate::kernels::axial_three_pi::{Channel, Momenta, ThreePion, angular_rule};
use crate::kernels::vector_xs::{ALPHA_EM, FPI};

type Projections<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

fn projections(py: Python<'_>, pairs: impl Iterator<Item = (f64, f64)>) -> Projections<'_> {
    let (transverse, longitudinal): (Vec<f64>, Vec<f64>) = pairs.unzip();
    (transverse.into_pyarray(py), longitudinal.into_pyarray(py))
}

/// Return `H^μ H^ν*` for a `(4, N)` complex batch as `(16, N)`, row-major
/// in `(μ, ν)`.
#[pyfunction]
fn hadronic_tensor<'py>(
    py: Python<'py>,
    current: PyReadonlyArray2<'py, Complex64>,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let currents = components::<_, 4>(&current, "current")?;
    Ok(component_major(
        py,
        currents.samples().map(|h| {
            let tensor = axial_tensors::hadronic_tensor(&h);
            std::array::from_fn::<_, 16, _>(|k| tensor[k / 4][k % 4])
        }),
    ))
}

/// Return the `(T, L)` projections of a `(4, N)` complex current batch
/// against a `(4, N)` real momentum batch.
#[pyfunction]
fn current_projections<'py>(
    py: Python<'py>,
    current: PyReadonlyArray2<'py, Complex64>,
    q: PyReadonlyArray2<'py, f64>,
) -> PyResult<Projections<'py>> {
    let currents = components::<_, 4>(&current, "current")?;
    let momenta = components::<_, 4>(&q, "q")?;
    Ok(projections(
        py,
        currents
            .samples()
            .zip(momenta.samples())
            .map(|(h, q)| axial_tensors::current_projections(&h, &q)),
    ))
}

/// Return the `(T, L)` projections of a `(16, N)` Hermitian tensor batch,
/// row-major in `(μ, ν)`, against a `(4, N)` momentum batch.
///
/// # Errors
///
/// `ValueError` if any sample overflows, has a materially negative
/// projected density, or is ill-conditioned for its `q` at `rtol`. A batch
/// failing in several ways reports the overflow first, then the negative
/// density.
#[pyfunction]
fn tensor_projections<'py>(
    py: Python<'py>,
    tensor: PyReadonlyArray2<'py, Complex64>,
    q: PyReadonlyArray2<'py, f64>,
    rtol: f64,
) -> PyResult<Projections<'py>> {
    let tensors = components::<_, 16>(&tensor, "tensor")?;
    let momenta = components::<_, 4>(&q, "q")?;
    let results: Vec<Result<(f64, f64), ProjectionError>> = tensors
        .samples()
        .zip(momenta.samples())
        .map(|(w, q)| {
            let rows: [[Complex64; 4]; 4] =
                std::array::from_fn(|mu| std::array::from_fn(|nu| w[4 * mu + nu]));
            axial_tensors::tensor_projections(&rows, &q, rtol)
        })
        .collect();
    if let Some(error) = results.iter().filter_map(|r| r.err()).max() {
        return Err(PyValueError::new_err(match error {
            ProjectionError::Overflow => "The tensor calculation overflowed; rescale the inputs.",
            ProjectionError::NegativeDensity => "tensor has a negative projected density.",
            ProjectionError::IllConditioned => {
                "tensor projection is ill-conditioned for this q: its roundoff bound \
                 exceeds rtol times the rest-frame norm. Project the current with \
                 current_projections or supply the tensor in the q rest frame."
            }
        }));
    }
    Ok(projections(py, results.into_iter().flatten()))
}

/// Integrate `(M, K)` transverse and longitudinal densities against
/// `(M, K)` weights over their last axis.
///
/// # Errors
///
/// `ValueError` if the three arrays differ in shape or are not
/// C-contiguous.
#[pyfunction]
fn integrate_spectral_functions<'py>(
    py: Python<'py>,
    transverse: PyReadonlyArray2<'py, f64>,
    longitudinal: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray2<'py, f64>,
) -> PyResult<Projections<'py>> {
    let shape = weights.shape();
    if transverse.shape() != shape || longitudinal.shape() != shape {
        return Err(PyValueError::new_err(
            "densities and weights must share one shape.",
        ));
    }
    let (rows, width) = (shape[0], shape[1]);
    let (transverse, longitudinal, measure) = (
        contiguous(&transverse)?,
        contiguous(&longitudinal)?,
        contiguous(&weights)?,
    );
    Ok(projections(
        py,
        (0..rows).map(|i| {
            let row = i * width..(i + 1) * width;
            (
                axial_tensors::integrate(&transverse[row.clone()], &measure[row.clone()]),
                axial_tensors::integrate(&longitudinal[row.clone()], &measure[row]),
            )
        }),
    ))
}

fn contiguous<'a>(array: &'a PyReadonlyArray2<'_, f64>) -> PyResult<&'a [f64]> {
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err("densities and weights must be C-contiguous."))
}

fn three_pi(pion_mass: f64, decay_constant: f64, neutral: bool) -> ThreePion {
    ThreePion {
        channel: if neutral {
            Channel::Neutral
        } else {
            Channel::Charged
        },
        pion_mass,
        decay_constant,
    }
}

/// Split the 12 components of one `(4, 3)` row-major event into rows.
fn event(components: [f64; 12]) -> Momenta {
    std::array::from_fn(|mu| std::array::from_fn(|i| components[3 * mu + i]))
}

/// Return the LO three-pion current of a `(12, N)` momentum batch, row-major
/// in `(μ, particle)`, as `(4, N)`, dimensionless.
#[pyfunction]
fn three_pi_current<'py>(
    py: Python<'py>,
    momenta: PyReadonlyArray2<'py, f64>,
    g3: f64,
    pion_mass: f64,
    decay_constant: f64,
    neutral: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let events = components::<_, 12>(&momenta, "momenta")?;
    let model = three_pi(pion_mass, decay_constant, neutral);
    Ok(component_major(
        py,
        events.samples().map(|p| model.current(&event(p), g3)),
    ))
}

/// Return the spin-averaged weight of a `(12, N)` momentum batch,
/// dimensionless.
#[pyfunction]
fn three_pi_differential_weight<'py>(
    py: Python<'py>,
    momenta: PyReadonlyArray2<'py, f64>,
    g3: f64,
    pion_mass: f64,
    decay_constant: f64,
    neutral: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let events = components::<_, 12>(&momenta, "momenta")?;
    let model = three_pi(pion_mass, decay_constant, neutral);
    let weights: Vec<f64> = events
        .samples()
        .map(|p| model.differential_weight(&event(p), g3))
        .collect();
    Ok(weights.into_pyarray(py))
}

/// Return `(A_T, A_L)` in MeV² at each energy of a 1-D batch (MeV), with
/// a `quadrature_order`-point Gauss–Legendre rule.
#[pyfunction]
fn three_pi_spectral_functions<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<'py, f64>,
    g3: f64,
    pion_mass: f64,
    decay_constant: f64,
    neutral: bool,
    quadrature_order: usize,
) -> PyResult<Projections<'py>> {
    let model = three_pi(pion_mass, decay_constant, neutral);
    let rule = angular_rule(quadrature_order);
    Ok(projections(
        py,
        energies
            .as_array()
            .iter()
            .map(|&energy| model.spectral_functions(energy, g3, &rule)),
    ))
}

/// A meson block as `(masses, widths, mixing_angle, decay_constant)`, in
/// MeV and radians.
type Block = ([f64; 3], [f64; 3], f64, f64);
/// An invisible cut as `(dm_mass, strength)`, in MeV and 1/MeV.
type Cut = Option<(f64, f64)>;

fn meson_block((masses, widths, mixing_angle, decay_constant): Block) -> MesonBlock {
    MesonBlock {
        masses,
        widths,
        mixing_angle,
        decay_constant,
    }
}

fn invisible_cut(cut: Cut) -> Option<InvisibleCut> {
    cut.map(|(dm_mass, strength)| InvisibleCut { dm_mass, strength })
}

/// Return the mixing strengths `c_P` of `(π⁰, η, η′)` in MeV.
#[pyfunction]
fn pole_source_couplings(block: Block, couplings: [f64; 3]) -> [f64; 3] {
    meson_block(block).source_couplings(&couplings)
}

/// Return the complex meson-pole source self-energy in MeV² at each
/// energy of a 1-D batch (MeV).
#[pyfunction]
fn pole_source_self_energy<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<'py, f64>,
    block: Block,
    couplings: [f64; 3],
    cut: Cut,
) -> Bound<'py, PyArray1<Complex64>> {
    let block = meson_block(block);
    let cut = invisible_cut(cut);
    let values: Vec<Complex64> = energies
        .as_array()
        .iter()
        .map(|&q| block.source_self_energy(q, &couplings, cut.as_ref()))
        .collect();
    values.into_pyarray(py)
}

/// Return the `(3, N)` mixing expansion parameters of a 1-D batch (MeV).
#[pyfunction]
fn pole_mixing_expansion<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<'py, f64>,
    block: Block,
    couplings: [f64; 3],
    mediator_mass: f64,
) -> Bound<'py, PyArray2<f64>> {
    let block = meson_block(block);
    let energies = energies.as_array();
    component_major(
        py,
        energies
            .iter()
            .map(|&q| block.mixing_expansion(q, &couplings, mediator_mass)),
    )
}

/// Return `Γ(P → χχ̄)` of `(π⁰, η, η′)` in MeV.
#[pyfunction]
fn pole_invisible_widths(block: Block, couplings: [f64; 3], cut: (f64, f64)) -> [f64; 3] {
    let (dm_mass, strength) = cut;
    meson_block(block).invisible_widths(&couplings, &InvisibleCut { dm_mass, strength })
}

/// Return the dimensionless complex `γγ` amplitude `𝒜` at each energy of a
/// 1-D batch (MeV); `triangles` is `(masses, couplings)` for `(e, μ, τ, c)`.
#[pyfunction]
fn gamma_gamma_amplitude<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<'py, f64>,
    block: Block,
    couplings: [f64; 3],
    triangles: ([f64; 4], [f64; 4]),
    cut: Cut,
) -> Bound<'py, PyArray1<Complex64>> {
    let block = meson_block(block);
    let (masses, triangle_couplings) = triangles;
    let triangles = Triangles {
        masses,
        couplings: triangle_couplings,
    };
    let cut = invisible_cut(cut);
    let values: Vec<Complex64> = energies
        .as_array()
        .iter()
        .map(|&q| {
            axial_poles::gamma_gamma_amplitude(&block, q, &couplings, &triangles, cut.as_ref())
        })
        .collect();
    values.into_pyarray(py)
}

/// Return the `γγ` source-longitudinal density in MeV² at each energy of a
/// 1-D batch (MeV); arguments as [`gamma_gamma_amplitude`] plus `alpha`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gamma_gamma_density<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<'py, f64>,
    block: Block,
    couplings: [f64; 3],
    triangles: ([f64; 4], [f64; 4]),
    alpha: f64,
    cut: Cut,
) -> Bound<'py, PyArray1<f64>> {
    let block = meson_block(block);
    let (masses, triangle_couplings) = triangles;
    let triangles = Triangles {
        masses,
        couplings: triangle_couplings,
    };
    let cut = invisible_cut(cut);
    let values: Vec<f64> = energies
        .as_array()
        .iter()
        .map(|&q| {
            axial_poles::gamma_gamma_density(&block, q, &couplings, &triangles, alpha, cut.as_ref())
        })
        .collect();
    values.into_pyarray(py)
}

static NEUTRAL_THREE_PION_RULE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();

#[derive(Clone, Copy)]
enum HadronicChannel {
    TwoBody(TwoBody, f64),
    ChargedThreePion,
    NeutralThreePion,
    EtaPionPair { neutral: bool },
}

impl HadronicChannel {
    fn parse(name: &str, mesons: &MesonBlock) -> PyResult<Self> {
        let channel = match name {
            "pi pi" => Self::TwoBody(TwoBody::ChargedPions, MASS_PI),
            "k k" => Self::TwoBody(TwoBody::ChargedKaons, MASS_K),
            "k0 k0" => Self::TwoBody(TwoBody::NeutralKaons, MASS_K0),
            "pi0 g" => Self::TwoBody(TwoBody::radiative(0, mesons), mesons.masses[0]),
            "eta g" => Self::TwoBody(TwoBody::radiative(1, mesons), mesons.masses[1]),
            "etap g" => Self::TwoBody(TwoBody::radiative(2, mesons), mesons.masses[2]),
            "pi pi pi0" => Self::ChargedThreePion,
            "pi0 pi0 pi0" => Self::NeutralThreePion,
            "eta pi pi" => Self::EtaPionPair { neutral: false },
            "eta pi0 pi0" => Self::EtaPionPair { neutral: true },
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown hadronic channel {name:?}."
                )));
            }
        };
        Ok(channel)
    }

    fn vector_active(self, vector: VectorCurrent, mesons: &MesonBlock, rcht: bool) -> bool {
        match self {
            Self::TwoBody(channel, _) => {
                if rcht {
                    channel.source_weights(vector) != [0.0; 3]
                } else {
                    channel.chpt_charge(vector) != 0.0
                }
            }
            Self::ChargedThreePion => vector.u + vector.d != 0.0,
            Self::NeutralThreePion => false,
            Self::EtaPionPair { neutral } => {
                !neutral && mesons.generators()[1][0] * (vector.u - vector.d) != 0.0
            }
        }
    }

    fn resonances(
        self,
        vector: VectorCurrent,
        axial: [f64; 3],
        mesons: &MesonBlock,
    ) -> Vec<(f64, f64)> {
        match self {
            Self::TwoBody(channel, _) => [VECTOR_POLES.rho, VECTOR_POLES.omega, VECTOR_POLES.phi]
                .into_iter()
                .zip(channel.source_weights(vector))
                .filter_map(|(pole, weight)| (weight != 0.0).then_some((pole.mass, pole.width)))
                .collect(),
            Self::ChargedThreePion => {
                let mut poles = Vec::new();
                if self.vector_active(vector, mesons, true) {
                    poles.push((VECTOR_POLES.omega.mass, VECTOR_POLES.omega.width));
                }
                if axial[0] != axial[1] {
                    poles.push((three_body::A1_MASS, three_body::A1_WIDTH));
                }
                poles
            }
            Self::EtaPionPair { .. } if self.vector_active(vector, mesons, true) => {
                vec![(VECTOR_POLES.rho.mass, VECTOR_POLES.rho.width)]
            }
            _ => Vec::new(),
        }
    }

    fn densities(
        self,
        q: f64,
        vector: VectorCurrent,
        axial: &[f64; 3],
        mesons: &MesonBlock,
        cut: Option<&InvisibleCut>,
        rcht: bool,
    ) -> (f64, f64) {
        match self {
            Self::TwoBody(channel, mass) => {
                let fpi = if rcht { mesons.decay_constant } else { FPI };
                let transverse = channel.transverse(
                    q,
                    mass,
                    vector,
                    fpi,
                    ALPHA_EM,
                    rcht.then_some(&VECTOR_POLES),
                );
                (transverse, 0.0)
            }
            Self::ChargedThreePion => {
                let pion = if rcht { MASS_PI } else { MASS_PI0 };
                let masses = [pion, pion, MASS_PI0];
                let transverse = three_body::box_anomaly(q, masses, vector, None, rcht);
                if rcht {
                    let axial = three_body::rcht_three_pion_axial(q, axial[0] - axial[1]);
                    (transverse + axial.transverse, axial.longitudinal)
                } else {
                    (transverse, 0.0)
                }
            }
            Self::NeutralThreePion => {
                let pion = three_pi(MASS_PI0, mesons.decay_constant, true);
                // The RChT four-pion mass vertex uses the charged-pion mass.
                // The virtual pion and the final-state momenta use the
                // neutral-pion mass.
                let mass_vertex = if rcht {
                    (MASS_PI / MASS_PI0).powi(2)
                } else {
                    1.0
                };
                let g3 = 0.5 * (axial[0] - axial[1]) * mass_vertex;
                let rule = NEUTRAL_THREE_PION_RULE.get_or_init(|| angular_rule(48));
                pion.spectral_functions(q, g3, rule)
            }
            Self::EtaPionPair { neutral } => {
                let pion = if neutral { MASS_PI0 } else { MASS_PI };
                let masses = [pion, pion, mesons.masses[1]];
                let transverse = if neutral {
                    0.0
                } else {
                    let projection = mesons.generators()[1][0];
                    three_body::box_anomaly(q, masses, vector, Some(projection), rcht)
                };
                let longitudinal =
                    three_body::eta_longitudinal(q, masses, mesons, axial, cut, neutral);
                (transverse, longitudinal)
            }
        }
    }
}

/// Return whether the specified channel couples to the vector source for
/// this choice of theory. Vector and axial couplings are ordered (u, d, s).
#[pyfunction]
fn hadronic_vector_active(
    channel: &str,
    vector: [f64; 3],
    block: Block,
    rcht: bool,
) -> PyResult<bool> {
    let mesons = meson_block(block);
    let [u, d, s] = vector;
    let vector = VectorCurrent { u, d, s };
    Ok(HadronicChannel::parse(channel, &mesons)?.vector_active(vector, &mesons, rcht))
}

/// Return the RChT pole masses and nominal widths in MeV for the
/// supplied source, before kinematic and validity filtering.
#[pyfunction]
fn hadronic_resonances(
    channel: &str,
    vector: [f64; 3],
    axial: [f64; 3],
    block: Block,
) -> PyResult<Vec<(f64, f64)>> {
    let mesons = meson_block(block);
    let [u, d, s] = vector;
    let vector = VectorCurrent { u, d, s };
    Ok(HadronicChannel::parse(channel, &mesons)?.resonances(vector, axial, &mesons))
}

/// Return the new channels' spectral densities (A_T, A_L) in MeV² for a
/// 1-D batch of energies (MeV). For the charged three-pion channel the
/// ChPT result contains the vector density; its axial density already
/// has a separate entry point.
#[pyfunction(signature = (channel, energies, vector, axial, block, cut, rcht))]
#[allow(clippy::too_many_arguments)]
fn hadronic_densities<'py>(
    py: Python<'py>,
    channel: &str,
    energies: PyReadonlyArray1<'py, f64>,
    vector: [f64; 3],
    axial: [f64; 3],
    block: Block,
    cut: Cut,
    rcht: bool,
) -> PyResult<Projections<'py>> {
    let mesons = meson_block(block);
    let cut = invisible_cut(cut);
    let [u, d, s] = vector;
    let vector = VectorCurrent { u, d, s };
    let channel = HadronicChannel::parse(channel, &mesons)?;
    Ok(projections(
        py,
        energies
            .as_array()
            .iter()
            .map(|&q| channel.densities(q, vector, &axial, &mesons, cut.as_ref(), rcht)),
    ))
}

type DomainRow = (
    String,
    String,
    f64,
    Option<f64>,
    Option<f64>,
    String,
    bool,
    bool,
    u8,
);

/// Return immutable description metadata for one declared hadronic theory.
#[pyfunction]
fn domain_declarations(theory: &str) -> PyResult<Vec<DomainRow>> {
    if theory != "chpt" && theory != "rcht" {
        return Err(PyValueError::new_err("theory must be 'chpt' or 'rcht'."));
    }
    Ok(crate::kernels::axial_domains::DOMAINS
        .iter()
        .filter(|d| d.theory == "both" || d.theory == theory)
        .map(|d| {
            (
                d.channel.into(),
                d.source.into(),
                d.threshold,
                d.ceiling,
                if theory == "chpt" {
                    d.chpt_warning_above
                } else {
                    None
                },
                if d.quality == "theory" {
                    if theory == "chpt" { "lo" } else { "resonance" }
                } else {
                    d.quality
                }
                .into(),
                d.rate,
                d.transverse,
                d.yields,
            )
        })
        .collect())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(domain_declarations, module)?)?;
    module.add_function(wrap_pyfunction!(hadronic_tensor, module)?)?;
    module.add_function(wrap_pyfunction!(current_projections, module)?)?;
    module.add_function(wrap_pyfunction!(tensor_projections, module)?)?;
    module.add_function(wrap_pyfunction!(integrate_spectral_functions, module)?)?;
    module.add_function(wrap_pyfunction!(three_pi_current, module)?)?;
    module.add_function(wrap_pyfunction!(three_pi_differential_weight, module)?)?;
    module.add_function(wrap_pyfunction!(three_pi_spectral_functions, module)?)?;
    module.add_function(wrap_pyfunction!(pole_source_couplings, module)?)?;
    module.add_function(wrap_pyfunction!(pole_source_self_energy, module)?)?;
    module.add_function(wrap_pyfunction!(pole_mixing_expansion, module)?)?;
    module.add_function(wrap_pyfunction!(pole_invisible_widths, module)?)?;
    module.add_function(wrap_pyfunction!(gamma_gamma_amplitude, module)?)?;
    module.add_function(wrap_pyfunction!(gamma_gamma_density, module)?)?;
    module.add_function(wrap_pyfunction!(hadronic_vector_active, module)?)?;
    module.add_function(wrap_pyfunction!(hadronic_densities, module)?)?;
    module.add_function(wrap_pyfunction!(hadronic_resonances, module)?)?;
    Ok(())
}
