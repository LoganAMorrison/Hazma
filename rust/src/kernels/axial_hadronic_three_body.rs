//! Three-pseudoscalar currents of the neutral vector and axial sources.
//!
//! The parity-odd vector current is normal to the three-momentum plane;
//! the axial current lies in it. Their spin-averaged transverse densities
//! add incoherently. Poles within each amplitude interfere before squaring.

use std::f64::consts::PI;
use std::sync::OnceLock;

use num_complex::Complex64;

use super::axial_channels::{VECTOR_POLES, VectorCurrent, VectorPole};
use super::axial_poles::{InvisibleCut, MesonBlock};
use super::axial_three_pi::{angular_rule, gauss_legendre};

type Four = [f64; 4];
type Current = [Complex64; 4];
type Rule = Vec<(f64, f64)>;

const F: f64 = 92.2;
pub(crate) const A1_MASS: f64 = 1230.0;
pub(crate) const A1_WIDTH: f64 = 420.0;
const KAPPA: f64 = 0.153856;
const BETA: f64 = 0.940816;
const RHO_CHARGED: VectorPole = VectorPole {
    mass: 775.11,
    width: 149.1,
};

fn dot(a: Four, b: Four) -> f64 {
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
}

fn contract(a: Four, b: Current) -> Complex64 {
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
}

fn add(a: Four, b: Four) -> Four {
    std::array::from_fn(|i| a[i] + b[i])
}

pub struct Event {
    pub momenta: [Four; 3],
    pub measure: f64,
}

impl Event {
    fn pair_invariant(&self, i: usize, j: usize) -> f64 {
        let pair = add(self.momenta[i], self.momenta[j]);
        dot(pair, pair)
    }
}

// This order resolves the running rho across the Dalitz region up to 1.6 GeV.
const DALITZ_ORDER: usize = 96;
static DALITZ_RULE: OnceLock<(Rule, Rule)> = OnceLock::new();

fn dalitz_cosine_rules(order: usize) -> (Rule, Rule) {
    let outer = angular_rule(order);
    let inner = outer
        .iter()
        .map(|&(theta, weight)| (theta.cos(), weight * theta.sin()))
        .collect();
    (outer, inner)
}

/// Integrate dPhi3 over the invariant mass and internal helicity angle
/// of the first two particles. The measure excludes the identical-particle
/// factor, which belongs to the channel.
pub fn for_each_event(q: f64, masses: [f64; 3], sample: impl FnMut(Event)) {
    let (outer, inner) =
        DALITZ_RULE.get_or_init(|| (angular_rule(DALITZ_ORDER), gauss_legendre(DALITZ_ORDER)));
    for_each_event_with_rules(q, masses, outer, inner, sample);
}

fn for_each_event_with_rules(
    q: f64,
    masses: [f64; 3],
    outer: &[(f64, f64)],
    inner: &[(f64, f64)],
    mut sample: impl FnMut(Event),
) {
    let [m1, m2, spectator_mass] = masses;
    let pair_min = m1 + m2;
    let threshold = pair_min + spectator_mass;
    if q <= threshold {
        return;
    }
    let s_min = pair_min.powi(2);
    let span = (q - threshold) * (q + pair_min - spectator_mass);
    let norm = 128.0 * PI.powi(3) * q * q;
    for &(theta, weight) in outer {
        // Keep both distances to the Dalitz endpoints positive even
        // when their sum is much smaller than s_min.
        let (sin_half, cos_half) = (theta / 2.0).sin_cos();
        let from_min = span * sin_half.powi(2);
        let to_max = span * cos_half.powi(2);
        let m_pair = (s_min + from_min).sqrt();
        let p_star = (from_min * (from_min + 4.0 * m1 * m2)).sqrt() / (2.0 * m_pair);
        let lambda = (to_max * (to_max + 4.0 * q * spectator_mass)).sqrt();
        let p_spectator = lambda / (2.0 * q);
        let e_spectator = p_spectator.hypot(spectator_mass);
        let beta_gamma = p_spectator / m_pair;
        let gamma = beta_gamma.hypot(1.0);
        let e1_star = p_star.hypot(m1);
        let e2_star = p_star.hypot(m2);
        let measure = weight * span * theta.sin() / 2.0 * lambda * (2.0 * p_star / m_pair) / norm;
        for &(cosine, angular_weight) in inner {
            let px = p_star * (1.0 - cosine * cosine).sqrt();
            let pz = p_star * cosine;
            sample(Event {
                momenta: [
                    [
                        gamma * e1_star - beta_gamma * pz,
                        px,
                        0.0,
                        gamma * pz - beta_gamma * e1_star,
                    ],
                    [
                        gamma * e2_star + beta_gamma * pz,
                        -px,
                        0.0,
                        -gamma * pz - beta_gamma * e2_star,
                    ],
                    [e_spectator, 0.0, 0.0, p_spectator],
                ],
                measure: measure * angular_weight / 2.0,
            });
        }
    }
}

fn rho(q2: f64, pole: VectorPole) -> Complex64 {
    pole.form_factor(
        q2.max(0.0).sqrt(),
        2.0 * VECTOR_POLES.charged_pion_mass,
        true,
    )
}

/// Rho propagator with its running width in the transverse part only.
fn rho_proca(event: &Event, other: usize, pole: VectorPole) -> Current {
    let p = event.momenta[2];
    let b = event.momenta[other];
    let k = add(p, b);
    let d = std::array::from_fn(|mu| p[mu] - b[mu]);
    let s = dot(k, k);
    let mass_squared = pole.mass.powi(2);
    let width = pole.running_width(s.sqrt(), 2.0 * VECTOR_POLES.charged_pion_mass, true);
    let projection = dot(k, d) / s;
    let denominator = Complex64::new(s - mass_squared, pole.mass * width);
    std::array::from_fn(|mu| {
        let longitudinal = k[mu] * projection;
        (d[mu] - longitudinal) / denominator - longitudinal / mass_squared
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PionMode {
    NeutralSource,
    #[cfg(test)]
    ChargedSourceAllCharged,
    #[cfg(test)]
    ChargedSourceTwoNeutral,
}

impl PionMode {
    fn masses(self) -> [f64; 3] {
        let cp = VECTOR_POLES.charged_pion_mass;
        let np = VECTOR_POLES.neutral_pion_mass;
        match self {
            Self::NeutralSource => [cp, cp, np],
            #[cfg(test)]
            Self::ChargedSourceAllCharged => [cp; 3],
            #[cfg(test)]
            Self::ChargedSourceTwoNeutral => [np, np, cp],
        }
    }

    fn rho(self) -> VectorPole {
        #[cfg(test)]
        if self == Self::ChargedSourceAllCharged {
            return VECTOR_POLES.rho;
        }
        RHO_CHARGED
    }

    fn mass_term(self) -> f64 {
        #[cfg(test)]
        if self == Self::ChargedSourceAllCharged {
            return -2.0;
        }
        1.0
    }
}

/// The a1 contact and rho exchange after the source–a1 transverse projector.
fn a1_current(q: f64, event: &Event, rhos: [Current; 2]) -> Current {
    let g2 = VECTOR_POLES.rho.mass.powi(2) / (2.0 * F * F);
    let p = event.momenta[2];
    std::array::from_fn(|mu| {
        let contact = -BETA * KAPPA / (2.0 * F.powi(3))
            * (q * q * p[mu] - if mu == 0 { q * q * p[0] } else { 0.0 });
        let exchange: Complex64 = event.momenta[..2]
            .iter()
            .zip(rhos)
            .map(|(b, rho)| q * (b[0] * rho[mu] - b[mu] * rho[0]))
            .sum();
        contact - BETA * KAPPA * g2 / F * exchange
    })
}

fn spatial_norm(current: Current) -> f64 {
    current[1..].iter().map(|z| z.norm_sqr()).sum()
}

fn a1_partial_width(q: f64, outer: &[(f64, f64)], inner: &[(f64, f64)]) -> f64 {
    let mode = PionMode::NeutralSource;
    let mut integral = 0.0;
    for_each_event_with_rules(q, mode.masses(), outer, inner, |event| {
        let rhos = [
            rho_proca(&event, 1, mode.rho()),
            rho_proca(&event, 0, mode.rho()),
        ];
        integral += event.measure * spatial_norm(a1_current(q, &event, rhos)) / 3.0;
    });
    integral / (2.0 * q)
}

static A1_PROFILE: OnceLock<Rule> = OnceLock::new();

fn a1_width(q: f64) -> f64 {
    let threshold = PionMode::NeutralSource.masses().into_iter().sum::<f64>();
    if q <= threshold {
        return 0.0;
    }
    // The note normalizes the model's a1 -> 3pi shape at its pole and
    // interpolates it linearly on a uniform energy grid.
    let profile = A1_PROFILE.get_or_init(|| {
        // Use the quadrature employed in the published calibration of
        // the profile. The inner Dalitz variable has its own cosine map.
        let (outer, inner) = dalitz_cosine_rules(16);
        let scale = A1_WIDTH / a1_partial_width(A1_MASS, &outer, &inner);
        let grid_start = threshold + 1.0;
        let step = (2600.0 - grid_start) / 69.0;
        std::iter::once((threshold, 0.0))
            .chain((0..70).map(|i| {
                let energy = grid_start + f64::from(i) * step;
                (energy, scale * a1_partial_width(energy, &outer, &inner))
            }))
            .collect()
    });
    let upper = profile.partition_point(|&(node, _)| node < q);
    let (lo, w_lo) = profile[upper - 1];
    match profile.get(upper) {
        Some(&(hi, w_hi)) => w_lo + (w_hi - w_lo) * (q - lo) / (hi - lo),
        None => w_lo,
    }
}

fn three_pion_axial(
    q: f64,
    event: &Event,
    mode: PionMode,
    strength: f64,
    a1: Complex64,
) -> Current {
    let s = q * q;
    let g2 = VECTOR_POLES.rho.mass.powi(2) / (2.0 * F * F);
    let total = [q, 0.0, 0.0, 0.0];
    let [v1, v2, spectator] = event.momenta;
    let rhos = [
        rho_proca(event, 1, mode.rho()),
        rho_proca(event, 0, mode.rho()),
    ];
    let pion_mass = mode.masses()[2];
    let pion_width = if mode == PionMode::NeutralSource {
        7.8e-6
    } else {
        0.0
    };
    let identical = -q * spectator[0] + dot(v1, v2);
    let crossed = -event.pair_invariant(0, 1);
    let pion_vertex = (mode.mass_term() * VECTOR_POLES.charged_pion_mass.powi(2) - identical
        + crossed / 2.0)
        / (3.0 * F.powi(2));
    let pion_vertex =
        pion_vertex + g2 * (contract(add(total, v1), rhos[0]) + contract(add(total, v2), rhos[1]));
    let pion_pole =
        -F * pion_vertex / Complex64::new(s - pion_mass.powi(2), pion_mass * pion_width);
    let a1_vertex = a1_current(q, event, rhos);

    std::array::from_fn(|mu| {
        let contact = (3.0 * spectator[mu] - total[mu]) / (3.0 * F);
        strength
            * (contact
                + 2.0 * F * g2 * (rhos[0][mu] + rhos[1][mu])
                + pion_pole * total[mu]
                + a1 * a1_vertex[mu])
    })
}

fn a1_mixing(q: f64) -> Complex64 {
    KAPPA * q * q / Complex64::new(q * q - A1_MASS.powi(2), A1_MASS * a1_width(q))
}

#[derive(Clone, Copy, Default)]
pub struct Weights {
    pub vector: f64,
    pub transverse: f64,
    pub longitudinal: f64,
}

fn density(current: Current) -> Weights {
    Weights {
        vector: 0.0,
        transverse: spatial_norm(current) / 3.0,
        longitudinal: current[0].norm_sqr(),
    }
}

fn integrate(
    q: f64,
    masses: [f64; 3],
    symmetry: f64,
    weight: impl Fn(&Event) -> Weights,
) -> Weights {
    let mut result = Weights::default();
    for_each_event(q, masses, |event| {
        let w = weight(&event);
        let measure = symmetry * event.measure;
        result.vector += w.vector * measure;
        result.transverse += w.transverse * measure;
        result.longitudinal += w.longitudinal * measure;
    });
    result
}

/// RChT three-pion density (MeV²) from the neutral isovector axial source.
pub fn rcht_three_pion_axial(q: f64, strength: f64) -> Weights {
    let mode = PionMode::NeutralSource;
    if strength == 0.0 || q <= mode.masses().iter().sum() {
        return Weights::default();
    }
    let a1 = a1_mixing(q);
    integrate(q, mode.masses(), 1.0, |event| {
        density(three_pion_axial(q, event, mode, strength, a1))
    })
}

/// Vector-transverse density (MeV²) of charged pions plus pi0 or eta.
pub fn box_anomaly(
    q: f64,
    masses: [f64; 3],
    vector: VectorCurrent,
    eta: Option<f64>,
    rcht: bool,
) -> f64 {
    if q <= masses.iter().sum() {
        return 0.0;
    }
    let charge = match eta {
        None => 3.0 * (vector.u + vector.d),
        Some(projection) => projection * (vector.u - vector.d),
    };
    if charge == 0.0 {
        return 0.0;
    }
    let coupling = charge / (4.0 * PI * PI * F.powi(3));
    let resonance = if eta.is_some() {
        rho(q * q, VECTOR_POLES.rho)
    } else {
        VECTOR_POLES
            .omega
            .form_factor(q, VECTOR_POLES.neutral_pion_mass, false)
    };
    integrate(q, masses, 1.0, |event| {
        let form_factor = if !rcht {
            Complex64::new(1.0, 0.0)
        } else if eta.is_some() {
            -0.5 + 1.5 * resonance * rho(event.pair_invariant(0, 1), VECTOR_POLES.rho)
        } else {
            -0.5 + 0.5
                * resonance
                * (rho(event.pair_invariant(0, 1), VECTOR_POLES.rho)
                    + (VECTOR_POLES.rho.mass / RHO_CHARGED.mass).powi(2)
                        * (rho(event.pair_invariant(0, 2), RHO_CHARGED)
                            + rho(event.pair_invariant(1, 2), RHO_CHARGED)))
        };
        // In the event frame q times the cross product of two pions is
        // the only component of the Levi-Civita current.
        let normal = q * event.momenta[0][1] * event.momenta[2][3];
        Weights {
            vector: (coupling * normal).powi(2) * form_factor.norm_sqr() / 3.0,
            ..Weights::default()
        }
    })
    .vector
}

/// Longitudinal eta pi pi density (MeV²) with coherent eta and eta-prime
/// exchange. At this order the pion mass term gives a constant amplitude
/// across each Dalitz region.
pub fn eta_longitudinal(
    q: f64,
    masses: [f64; 3],
    mesons: &MesonBlock,
    axial: &[f64; 3],
    invisible: Option<&InvisibleCut>,
    neutral: bool,
) -> f64 {
    if q <= masses.iter().sum() {
        return 0.0;
    }
    let [_, eta, eta_prime] = mesons.generators().map(|lambda| lambda[0]);
    let mass_vertex = VECTOR_POLES.charged_pion_mass.powi(2) * eta / mesons.decay_constant;
    let poles = mesons.coherent_sum(q, &[0.0, eta, eta_prime], axial, invisible);
    let longitudinal = (mass_vertex / q).powi(2) * poles.norm_sqr();
    let symmetry = if neutral { 0.5 } else { 1.0 };
    integrate(q, masses, symmetry, |_| Weights {
        longitudinal,
        ..Weights::default()
    })
    .longitudinal
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unequal_mass_dalitz_events_are_on_shell_and_conserve_momentum() {
        let q = 1230.0;
        let masses = [
            VECTOR_POLES.charged_pion_mass,
            VECTOR_POLES.neutral_pion_mass,
            MESONS.masses[1],
        ];
        for_each_event(q, masses, |event| {
            let total = add(add(event.momenta[0], event.momenta[1]), event.momenta[2]);
            // The identities are exact analytically; bound the accumulated
            // floating-point error in the boost and the mass-shell contraction.
            assert!((total[0] - q).abs() < 2e-15 * q);
            assert!(total[1..].iter().all(|p| p.abs() < 2e-15 * q));
            for (p, mass) in event.momenta.into_iter().zip(masses) {
                assert!((dot(p, p) - mass * mass).abs() < 2e-15 * q * q);
            }
        });
    }

    #[test]
    fn rcht_axial_densities_match_the_independent_amplitude_assembly() {
        // Pinned research commit 3d9c6c7, version3/integrated/ax_xsec.py
        // with Dalitz quadrature order 80 and physical pion masses.
        for (q, t, l) in [
            (450.0, 3.2495213425456595e-5, 9.254926654779507e-7),
            (600.0, 0.007310175461291422, 1.2804466205553893e-5),
            (1200.0, 29.047821352032166, 0.00020195778970368933),
        ] {
            let d = rcht_three_pion_axial(q, 0.01);
            // The running-width grids have different internal quadrature
            // resolutions, and near the rho the angular integral converges
            // more slowly than below it.
            assert!(
                (d.transverse / t - 1.0).abs() < 3e-4,
                "{q}: {} != {t}",
                d.transverse
            );
            assert!(
                (d.longitudinal / l - 1.0).abs() < 3e-6,
                "{q}: {} != {l}",
                d.longitudinal
            );
        }
    }

    #[test]
    fn rcht_spectral_weights_converge_through_the_upper_domain() {
        let charged = VECTOR_POLES.charged_pion_mass;
        let eta_pions = [charged, charged, MESONS.masses[1]];
        let light_eta = Some(MESONS.generators()[1][0]);
        // Independent amplitude assembly at 3d9c6c7, using order-192
        // Dalitz quadrature. Order 128 agrees within 1.4e-11 relative across
        // the grid, well inside the production accuracy target of 1e-6.
        // The responses are charged three-pion A_T and A_L for g_A^u-g_A^d
        // = 0.01, and eta pi+ pi- A_T for VECTOR_TEST.
        for [q, pion_t, pion_l, eta_t] in [
            [925.0, 1.986426001059, 7.386234899399e-05, 0.05306414614451],
            [1000.0, 5.845681156142, 0.0001108741081853, 0.4094577936397],
            [1050.0, 11.42661268159, 0.0001370568952086, 1.05839022482],
            [1100.0, 21.65979050042, 0.0001616061322829, 2.348095538008],
            [1150.0, 31.86075762446, 0.000183382947835, 4.763792827954],
            [1200.0, 29.04782135409, 0.0002019577897093, 9.190005505828],
            [1230.0, 24.21075983441, 0.0002115450781632, 13.47462604899],
            [1250.0, 21.4042325598, 0.0002173064517274, 17.36768585652],
            [1300.0, 16.76908609361, 0.0002296212738347, 32.76773618497],
            [1323.122, 15.35290566218, 0.0002343703770124, 43.67224099537],
            [1350.0, 14.17434224064, 0.0002391977940093, 59.79696495742],
            [1400.0, 12.85104604132, 0.000246368426766, 98.06778292656],
            [1450.0, 12.24350286364, 0.000251465054724, 142.9529449198],
            [1500.0, 12.12389092914, 0.0002547991927213, 190.6064263294],
            [1550.0, 12.22433468035, 0.0002566526636347, 238.8500035964],
            [1600.0, 12.42418371374, 0.0002572744137067, 286.673336863],
        ] {
            let pions = rcht_three_pion_axial(q, 0.01);
            let eta = box_anomaly(q, eta_pions, VECTOR_TEST, light_eta, true);
            for (response, value, reference) in [
                ("three-pion transverse", pions.transverse, pion_t),
                ("three-pion longitudinal", pions.longitudinal, pion_l),
                ("eta-pion-pair transverse", eta, eta_t),
            ] {
                assert!(
                    (value / reference - 1.0).abs() < 1e-6,
                    "{q} MeV {response}: {value} != {reference}"
                );
            }
        }
    }

    fn tau_branching_fraction(mode: PionMode, dalitz_order: usize, energy_order: usize) -> f64 {
        let tau_mass: f64 = 1776.86;
        let tau_width = 6.582119569e-22 / 290.3e-15;
        let gfermi: f64 = 1.1663788e-11;
        let vud: f64 = 0.97373;
        let ew = 1.0201;
        let s_tau = tau_mass.powi(2);
        let norm = (gfermi * vud).powi(2) * ew / (32.0 * PI * PI * tau_mass.powi(3) * tau_width);
        let (outer, inner) = dalitz_cosine_rules(dalitz_order);
        // Use the energy interval of the calibration. Both charge modes
        // start at the same endpoint, just above the three-charged-pion threshold.
        let s_min = (3.0 * VECTOR_POLES.charged_pion_mass).powi(2) * 1.0001;
        let s_max = s_tau * 0.9999;
        let span = (s_max - s_min) / 2.0;
        // For pi- pi0 pi0 the reference Dalitz coordinates pair a charged
        // pion with a neutral pion. The current takes the unique pion last.
        let charged_first = mode == PionMode::ChargedSourceTwoNeutral;
        let mut masses = mode.masses();
        if charged_first {
            masses.rotate_right(1);
        }
        gauss_legendre(energy_order)
            .iter()
            .map(|&(x, w)| {
                let s = s_min + span * (x + 1.0);
                let q = s.sqrt();
                let a1 = a1_mixing(q);
                let mut transverse = 0.0;
                let mut longitudinal = 0.0;
                for_each_event_with_rules(q, masses, &outer, &inner, |mut event| {
                    if charged_first {
                        event.momenta.rotate_left(1);
                    }
                    let d = density(three_pion_axial(q, &event, mode, 0.5_f64.sqrt(), a1));
                    // Both charged modes have a pair of identical pions.
                    transverse += 0.5 * event.measure * d.transverse;
                    longitudinal += 0.5 * event.measure * d.longitudinal;
                });
                // The weak V−A current is twice the W source in the amplitude.
                norm * span
                    * w
                    * (s_tau - s).powi(2)
                    * 4.0
                    * (2.0 * transverse + (transverse + longitudinal) * s_tau / s)
            })
            .sum()
    }

    #[test]
    fn fitted_a1_reproduces_charged_tau_branching_fractions() {
        // Independent assembly in version3/integrated/ax_validate.py at
        // 3d9c6c7. At the original quadrature, only roundoff differs.
        // The refined quadrature checks that the charged-mode shift is
        // explained by the numerical resolution of the calibration itself.
        for (mode, calibrated, refined) in [
            (
                PionMode::ChargedSourceAllCharged,
                0.09028737100163996,
                0.09071587984158017,
            ),
            (
                PionMode::ChargedSourceTwoNeutral,
                0.09231490841413906,
                0.09230687383560877,
            ),
        ] {
            let actual = tau_branching_fraction(mode, 16, 24);
            assert!(
                (actual - calibrated).abs() < 1e-11,
                "{actual} != {calibrated}"
            );
            let actual = tau_branching_fraction(mode, 72, 144);
            assert!((actual - refined).abs() < 1e-11, "{actual} != {refined}");
        }
    }

    const VECTOR_TEST: VectorCurrent = VectorCurrent {
        u: 0.21,
        d: -0.13,
        s: 0.079,
    };
    const MESONS: MesonBlock = MesonBlock {
        masses: [134.9768, 547.862, 957.78],
        widths: [7.8e-6, 1.31e-3, 0.188],
        mixing_angle: -15.4 * PI / 180.0,
        decay_constant: 92.2,
    };

    #[test]
    fn anomalous_currents_reproduce_charged_three_body_spectral_weights() {
        let charged = VECTOR_POLES.charged_pion_mass;
        let pions = [charged, charged, VECTOR_POLES.neutral_pion_mass];
        let eta_pions = [charged, charged, MESONS.masses[1]];
        let light_eta = Some(MESONS.generators()[1][0]);
        // Independent amplitude assembly and order-96 quadrature, research
        // commit 3d9c6c7. The fixed-order integration over a running rho
        // crosses its two-pion cut at high q, so compare to 3e-5 there.
        for (q, masses, eta, rcht, expected) in [
            (450.0, pions, None, false, 6.79884759862596e-6),
            (780.0, pions, None, true, 11440.20884073982),
            (1100.0, pions, None, true, 204.9712687758577),
            (850.0, eta_pions, light_eta, false, 7.23158493668733e-6),
            (957.0, eta_pions, light_eta, true, 0.1456291752337743),
        ] {
            let density = box_anomaly(q, masses, VECTOR_TEST, eta, rcht);
            assert!(
                (density / expected - 1.0).abs() < 3e-5,
                "{q}: {density} != {expected}"
            );
        }

        let threshold = pions.iter().sum::<f64>();
        assert_eq!(box_anomaly(threshold, pions, VECTOR_TEST, None, false), 0.0);
        assert!(
            box_anomaly(
                f64::from_bits(threshold.to_bits() + 1),
                pions,
                VECTOR_TEST,
                None,
                false
            ) > 0.0
        );
        let isovector = VectorCurrent {
            u: 1.0,
            d: -1.0,
            s: 0.0,
        };
        assert_eq!(box_anomaly(780.0, pions, isovector, None, true), 0.0);
    }

    #[test]
    fn eta_longitudinal_matches_both_charge_modes_and_the_eta_prime_peak() {
        let cp = VECTOR_POLES.charged_pion_mass;
        let np = VECTOR_POLES.neutral_pion_mass;
        let eta = MESONS.masses[1];
        let axial = [0.004, -0.006, 0.003];
        // Independently assembled spectral functions at 3d9c6c7. The
        // longitudinal matrix element is constant over each Dalitz plot;
        // the relative tolerance covers the phase-space quadrature.
        for (q, expected_charged, expected_neutral) in [
            (850.0, 4.5468934035034754e-7, 4.3844900296501097e-7),
            (957.0, 0.06531110506033533, 0.03692925912074642),
            (1100.0, 2.971825328130154e-7, 1.5689836077649815e-7),
        ] {
            let charged = eta_longitudinal(q, [cp, cp, eta], &MESONS, &axial, None, false);
            let neutral = eta_longitudinal(q, [np, np, eta], &MESONS, &axial, None, true);
            assert!((charged / expected_charged - 1.0).abs() < 2e-11);
            assert!((neutral / expected_neutral - 1.0).abs() < 2e-11);
        }
        let isovector = [1.0, -1.0, 0.0];
        assert_eq!(
            eta_longitudinal(957.0, [cp, cp, eta], &MESONS, &isovector, None, false),
            0.0
        );
    }

    #[test]
    fn small_momentum_resonance_corrections_scale_quadratically() {
        use crate::kernels::axial_three_pi::{Channel, ThreePion};

        // Light pions let us probe q well below all spin-one masses, with
        // ample three-body phase space. The reference note checks the
        // residual ratio is proportional to q^2 to leading order.
        let pion_mass = VECTOR_POLES.neutral_pion_mass / 10.0;
        let lo_model = ThreePion {
            channel: Channel::Charged,
            pion_mass,
            decay_constant: F,
        };
        let rule = angular_rule(48);
        let residuals = [60.0, 120.0].map(|q| {
            let mode = PionMode::NeutralSource;
            let a1 = a1_mixing(q);
            let resonant = integrate(q, [pion_mass; 3], 1.0, |event| {
                density(three_pion_axial(q, event, mode, 1.0, a1))
            })
            .transverse;
            let chiral = lo_model.spectral_functions(q, 0.5, &rule).0;
            let anomalous_chiral = box_anomaly(q, [pion_mass; 3], VECTOR_TEST, None, false);
            let anomalous_resonant = box_anomaly(q, [pion_mass; 3], VECTOR_TEST, None, true);
            [
                resonant / chiral - 1.0,
                anomalous_resonant / anomalous_chiral - 1.0,
            ]
        });
        for i in 0..2 {
            assert!((0.0..0.03).contains(&residuals[0][i]), "{residuals:?}");
            assert!(
                (3.0..5.0).contains(&(residuals[1][i] / residuals[0][i])),
                "{residuals:?}"
            );
        }
    }
}
