//! Gauge-charge matching of U(1)' models onto the light axial mediator.
//!
//! The anomaly sums use gauge-basis charges. The neutral rotation instead
//! acts on canonically normalized fields and matches physical couplings.

use std::f64::consts::PI;

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

use crate::quad::{Ier, QuadOpts, quad};

/// Per-generation (Q, u_R, d_R, L, e_R, nu_R) gauge-basis charges.
/// An absent right-handed neutrino contributes zero.
pub type Generation = [f64; 6];

/// SM-singlet Dirac fermion gauge charges (left, right).
pub type Singlet = [f64; 2];

pub type Matched = ([[f64; 7]; 3], Singlet);

// Integer numerators with a common denominator of six retain the exact
// Standard Model hypercharges and fundamental Dynkin index 1/2.
const ANOMALY_WEIGHTS: [[i32; 6]; 6] = [
    [6, 9, 1, 6, 36, 36],       // Q
    [-3, 0, -8, -12, -18, -18], // u_R
    [-3, 0, -2, 6, -18, -18],   // d_R
    [0, 3, 3, -6, 12, 12],      // L
    [0, 0, -6, 6, -6, -6],      // e_R
    [0, 0, 0, 0, -6, -6],       // nu_R
];
const POWERS: [i32; 6] = [1, 1, 1, 2, 3, 1];
type ExactGeneration = [BigRational; 6];

fn rational(value: f64) -> BigRational {
    // The Python boundary validates finiteness before constructing a card.
    BigRational::from_float(value).expect("finite gauge charge")
}

fn integer(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

fn exact_anomalies(generations: &[ExactGeneration; 3], singlets: &[Singlet]) -> [Option<f64>; 6] {
    let singlets: Vec<_> = singlets.iter().map(|row| row.map(rational)).collect();
    std::array::from_fn(|column| {
        let mut sum = BigRational::zero();
        for generation in generations {
            for (charge, weights) in generation.iter().zip(ANOMALY_WEIGHTS) {
                if weights[column] != 0 {
                    sum += charge.pow(POWERS[column]) * integer(weights[column]) / integer(6);
                }
            }
        }
        if column >= 4 {
            for [left, right] in &singlets {
                sum += left.pow(POWERS[column]) - right.pow(POWERS[column]);
            }
        }
        if sum.is_zero() {
            return Some(0.0);
        }
        // Convert only after exact summation. Neither underflow nor overflow
        // may turn a proven nonzero rational into a certified zero.
        sum.to_f64()
            .filter(|value| value.is_finite() && *value != 0.0)
    })
}

/// Return (SU3²X, SU2²X, Y²X, YX², X³, grav²X) for all generations,
/// the dark fermion and its spectators. Finite input floats are interpreted
/// as exact binary rationals, with exact Standard Model rational weights.
/// None denotes a nonzero coefficient outside the representable f64 range.
pub fn anomalies(generations: &[Generation; 3], singlets: &[Singlet]) -> [Option<f64>; 6] {
    exact_anomalies(&generations.map(|row| row.map(rational)), singlets)
}

/// Evaluate the analytic basis 2 z_H Y + z_BL (B-L) before rounding its
/// derived generation charges. All supplied dark/spectator charges still
/// enter the exact anomaly sums.
pub fn hypercharge_anomalies(z_h: f64, z_bl: f64, singlets: &[Singlet]) -> [Option<f64>; 6] {
    let h = rational(z_h);
    let bl = rational(z_bl);
    let row = [
        (&h + &bl) / integer(3),
        (integer(4) * &h + &bl) / integer(3),
        (-integer(2) * &h + &bl) / integer(3),
        -&h - &bl,
        -integer(2) * &h - &bl,
        -bl,
    ];
    exact_anomalies(&std::array::from_fn(|_| row.clone()), singlets)
}

/// Evaluate the exact Yukawa-invariant basis; arbitrary doublet charges
/// are checked, and are not assumed to be anomaly-free.
pub fn single_doublet_anomalies(
    z_q: f64,
    z_l: f64,
    z_h: f64,
    singlets: &[Singlet],
) -> [Option<f64>; 6] {
    let q = rational(z_q);
    let l = rational(z_l);
    let h = rational(z_h);
    let row = [q.clone(), &q + &h, q - &h, l.clone(), &l - &h, l + h];
    exact_anomalies(&std::array::from_fn(|_| row.clone()), singlets)
}

#[derive(Clone, Copy)]
pub struct NeutralInput {
    /// New U(1)' gauge coupling g'.
    pub gauge_coupling: f64,
    /// Hypercharge kinetic mixing epsilon in -epsilon B_munu X^munu/2.
    pub epsilon: f64,
    /// VEV-weighted U(1)' doublet charge, sum(z_i v_i²) / sum(v_i²).
    pub doublet_average: f64,
    /// Physical lighter-state mass in MeV.
    pub mediator_mass: f64,
    /// Before-mixing Z mass in MeV.
    pub z_mass: f64,
    pub alpha_em: f64,
    pub sw2: f64,
    /// A Yukawa-invariant one-doublet configuration. Here the axial
    /// cancellation is exact before the mass-suppressed correction.
    pub single_doublet: bool,
}

struct NeutralRotation {
    /// X component of the light eigenstate in the original gauge basis.
    x_gauge: f64,
    /// Z component of the light eigenstate in the canonical basis.
    z: f64,
    /// Physical new mass squared divided by the before-mixing Z mass squared.
    mass_ratio_squared: f64,
    gz: f64,
    gy: f64,
    input: NeutralInput,
}

impl NeutralRotation {
    fn new(input: NeutralInput) -> Self {
        let e = (4.0 * PI * input.alpha_em).sqrt();
        let sw = input.sw2.sqrt();
        let cw = (1.0 - input.sw2).sqrt();
        let gz = e / (sw * cw);
        let gy = e / cw;
        let kinetic_norm = ((1.0 - input.epsilon) * (1.0 + input.epsilon)).sqrt();
        let ratio = input.mediator_mass / input.z_mass;
        // In (A, Z, X) the photon remains massless. Find the null direction
        // of (M² - M_light²) using the Z row, whose diagonal is fixed.
        let gap = (input.z_mass - input.mediator_mass) / input.z_mass * (1.0 + ratio);
        let off_diagonal = (2.0 * input.gauge_coupling * input.doublet_average
            + input.epsilon * gy)
            / (gz * kinetic_norm);
        let norm = gap.hypot(off_diagonal);
        Self {
            x_gauge: (gap / norm) / kinetic_norm,
            z: -off_diagonal / norm,
            mass_ratio_squared: ratio * ratio,
            gz,
            gy,
            input,
        }
    }

    fn fermion(&self, left: f64, right: f64, t3: f64, electric_charge: f64) -> [f64; 2] {
        let z_vector = 0.5 * left + 0.5 * right;
        let standard_z = 0.5 * t3 - self.input.sw2 * electric_charge;
        let vector = self.x_gauge
            * (self.input.gauge_coupling * z_vector
                + self.input.epsilon * self.gy * (electric_charge - 0.5 * t3))
            - self.z * self.gz * standard_z;
        let axial_charge = if self.input.single_doublet {
            0.0
        } else {
            0.5 * right - 0.5 * left - self.input.doublet_average * t3
        };
        let axial = self.x_gauge * self.input.gauge_coupling * axial_charge
            + self.z * (self.gz * t3 / 2.0) * self.mass_ratio_squared;
        [vector, axial]
    }

    fn generation(&self, [q, u, d, l, e, _nu_r]: Generation) -> [f64; 7] {
        let [gvu, gau] = self.fermion(q, u, 0.5, 2.0 / 3.0);
        let [gvd, gad] = self.fermion(q, d, -0.5, -1.0 / 3.0);
        let [gve, gae] = self.fermion(l, e, -0.5, -1.0);
        let cnu = self.x_gauge
            * (self.input.gauge_coupling * l - self.input.epsilon * self.gy / 2.0)
            - self.z * self.gz / 2.0;
        [gvu, gau, gvd, gad, gve, gae, cnu]
    }
}

/// Return the three sets of (gVu, gAu, gVd, gAd, gVe, gAe, cNuL) and
/// the dark couplings (gVchi, gAchi) for the light mass eigenstate.
pub fn match_neutral(
    input: NeutralInput,
    generations: [Generation; 3],
    [dark_left, dark_right]: Singlet,
) -> Matched {
    let rotation = NeutralRotation::new(input);
    let matched = generations.map(|generation| rotation.generation(generation));
    let factor = rotation.x_gauge * input.gauge_coupling;
    let left = dark_left * factor;
    let right = dark_right * factor;
    (
        matched,
        [0.5 * left + 0.5 * right, 0.5 * right - 0.5 * left],
    )
}

/// Convert gauge-basis vector and axial charges ordered (u,d,e,nu)
/// into doublet and singlet charges, enforcing each shared left charge.
pub fn from_vector_axial(vector: [f64; 4], axial: [f64; 4]) -> Option<Generation> {
    let left: [f64; 4] = std::array::from_fn(|i| vector[i] - axial[i]);
    let right: [f64; 4] = std::array::from_fn(|i| vector[i] + axial[i]);
    let shared = |i: usize, j: usize| {
        let scale = vector[i]
            .abs()
            .max(axial[i].abs())
            .max(vector[j].abs())
            .max(axial[j].abs());
        (left[i] - left[j]).abs() <= 8.0 * f64::EPSILON * scale
    };
    if !shared(0, 1) || !shared(2, 3) {
        return None;
    }
    Some([
        0.5 * left[0] + 0.5 * left[1],
        right[0],
        right[1],
        0.5 * left[2] + 0.5 * left[3],
        right[2],
        right[3],
    ])
}

/// Yukawa-invariant charges for a single Higgs doublet.
pub fn single_doublet(z_q: f64, z_l: f64, z_h: f64) -> Generation {
    [z_q, z_q + z_h, z_q - z_h, z_l, z_l - z_h, z_l + z_h]
}

/// Gauge charges 2 z_H Y + z_BL (B-L). The neutrino entry includes nu_R.
pub fn hypercharge_aligned(z_h: f64, z_bl: f64) -> Generation {
    [
        (z_h + z_bl) / 3.0,
        (4.0 * z_h + z_bl) / 3.0,
        (-2.0 * z_h + z_bl) / 3.0,
        -z_h - z_bl,
        -2.0 * z_h - z_bl,
        -z_bl,
    ]
}

/// Eq. uv-massrel in terms of coupling magnitudes. Returns the tree-level
/// mass lower bound (MeV), axial coupling upper bound, and whether the
/// phase-locking and mass inequalities hold.
pub fn h1h2s_bounds(
    mediator_mass: f64,
    quark_axial: f64,
    dark_axial: f64,
    vev: f64,
) -> (f64, f64, bool) {
    let quark = quark_axial.abs();
    let dark = dark_axial.abs();
    let coefficient = 2.0 * vev * quark.sqrt();
    let minimum_mass = coefficient * (dark - quark).max(0.0).sqrt();
    let maximum_dark_axial = quark + (mediator_mass / coefficient).powi(2);
    (
        minimum_mass,
        maximum_dark_axial,
        dark > quark && mediator_mass >= minimum_mass,
    )
}

/// Convert dimensionless vector and axial strengths into gauge charges.
pub fn singlet_charges(vector: f64, axial: f64, g: f64) -> Singlet {
    [(vector - axial) / g, (vector + axial) / g]
}

/// Match the photon loop as a coupling -e epsilon Q_f and add the direct
/// muon and tau currents. The lepton flavor signs follow the gauge charges.
pub fn secluded_couplings(
    mass: f64,
    coupling: f64,
    muon: f64,
    tau: f64,
    alpha: f64,
) -> Option<(f64, [[f64; 7]; 3])> {
    let [epsilon, electron] = secluded_mixing(mass, coupling, muon, tau, alpha)?;
    let up = -2.0 * electron / 3.0;
    let down = electron / 3.0;
    let visible = [0.0, coupling, -coupling]
        .map(|direct| [up, 0.0, down, 0.0, electron + direct, 0.0, direct]);
    Some((epsilon, visible))
}

/// Finite muon-minus-tau photon kinetic mixing and the physical electron
/// vector coupling below dimuon threshold. There is no UV contact term.
fn secluded_mixing(mass: f64, coupling: f64, muon: f64, tau: f64, alpha: f64) -> Option<[f64; 2]> {
    let e = (4.0 * PI * alpha).sqrt();
    let log_masses = 2.0 * (tau / muon).ln();
    let integral = if mass == 0.0 {
        log_masses / 6.0
    } else {
        let r_mu = (mass / 2.0) / muon;
        let mu_gap = (muon - mass / 2.0) / muon * (1.0 + r_mu);
        let tau_ratio2 = ((mass / 2.0) / tau).powi(2);
        // First use the x -> 1-x symmetry, then t = 2x-1 and t = u².
        // The last map smooths the near-threshold logarithm at t=0.
        let mut integrand = |u: f64| {
            let t = u * u;
            let angular = (1.0 - t) * (1.0 + t);
            let log =
                log_masses + (-tau_ratio2 * angular).ln_1p() - (mu_gap + (r_mu * t).powi(2)).ln();
            0.5 * u * angular * log
        };
        let opts = QuadOpts {
            epsabs: 0.0,
            epsrel: 8e-13,
            ..QuadOpts::default()
        };
        let answer = quad(&mut integrand, 0.0, 1.0, &opts).ok()?;
        if answer.ier != Ier::Ok {
            return None;
        }
        answer.value
    };
    let epsilon = e * coupling / (2.0 * PI * PI) * integral;
    Some([epsilon, e * epsilon])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hypercharge_and_singlet_pair_anomalies_vanish_at_each_charge_scale() {
        for scale in [1e-150, 1e-8, 1.0, 1e80, 1e150] {
            let singlets = [[scale, -2.0 * scale], [-2.0 * scale, scale]];
            assert_eq!(
                hypercharge_anomalies(scale, 2.0 * scale, &singlets),
                [Some(0.0); 6]
            );
        }
    }

    #[test]
    fn nonzero_cubic_anomalies_remain_distinct_from_zero_outside_f64_range() {
        let generations = [[0.0; 6]; 3];
        for (scale, cubic) in [(1e-150, None), (1.0, Some(-6.0)), (1e150, None)] {
            let mut expected = [Some(0.0); 6];
            expected[4] = cubic;
            assert_eq!(
                anomalies(&generations, &[[scale, 0.0], [scale, 2.0 * scale]]),
                expected
            );
        }
    }

    #[test]
    fn secluded_mixing_matches_the_zero_momentum_logarithm() {
        let (g, mu, tau, alpha) = (3e-5, 105.6583755_f64, 1776.86, 1.0 / 137.035999);
        let electric_charge = (4.0 * PI * alpha).sqrt();
        let expected = electric_charge * g / (6.0 * PI.powi(2)) * (tau / mu).ln();
        let [epsilon, electron] = secluded_mixing(0.0, g, mu, tau, alpha).unwrap();
        // The analytic Feynman-parameter integral is exactly 1/6 at zero
        // momentum, so only the order of floating-point products differs.
        assert!((epsilon / expected - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!((electron / (electric_charge * expected) - 1.0).abs() <= 4.0 * f64::EPSILON);
    }
}
