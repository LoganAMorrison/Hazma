//! Gauge-charge matching of U(1)' models onto the light axial mediator.
//!
//! The anomaly sums use gauge-basis charges. The neutral rotation instead
//! acts on canonically normalized fields and matches physical couplings.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::quad::{Ier, QuadOpts, quad};

/// Per-generation (Q, u_R, d_R, L, e_R, nu_R) gauge-basis charges.
/// An absent right-handed neutrino contributes zero.
pub type Generation = [f64; 6];

/// SM-singlet Dirac fermion gauge charges (left, right).
pub type Singlet = [f64; 2];

pub type Matched = ([[f64; 7]; 3], Singlet);

const ANOMALY_WEIGHTS: [[f64; 6]; 6] = [
    [1.0, 1.5, 1.0 / 6.0, 1.0, 6.0, 6.0],      // Q
    [-0.5, 0.0, -4.0 / 3.0, -2.0, -3.0, -3.0], // u_R
    [-0.5, 0.0, -1.0 / 3.0, 1.0, -3.0, -3.0],  // d_R
    [0.0, 0.5, 0.5, -1.0, 2.0, 2.0],           // L
    [0.0, 0.0, -1.0, 1.0, -1.0, -1.0],         // e_R
    [0.0, 0.0, 0.0, 0.0, -1.0, -1.0],          // nu_R
];
const POWERS: [i32; 6] = [1, 1, 1, 2, 3, 1];

/// A residual in units of a local charge scale raised to the column's
/// degree. Keeping the scale separate delays over/underflow until output.
#[derive(Clone, Copy, Default)]
struct Residual {
    normalized: f64,
    scale: f64,
}

#[derive(Default)]
struct Accumulator {
    sum: f64,
    correction: f64,
    magnitude: f64,
}

impl Accumulator {
    fn add(&mut self, term: f64) {
        let updated = self.sum + term;
        // Neumaier compensation preserves a smaller sector between two
        // cancelling large sectors, regardless of the larger term's sign.
        self.correction += if self.sum.abs() >= term.abs() {
            (self.sum - updated) + term
        } else {
            (term - updated) + self.sum
        };
        self.sum = updated;
        self.magnitude += term.abs();
    }

    fn value(&self) -> f64 {
        self.sum + self.correction
    }
}

fn generation_residual(generation: Generation, column: usize) -> Option<Residual> {
    let scale = generation
        .iter()
        .zip(ANOMALY_WEIGHTS)
        .filter(|(_, weights)| weights[column] != 0.0)
        .fold(0.0_f64, |max, (charge, _)| max.max(charge.abs()));
    if scale == 0.0 {
        return Some(Residual::default());
    }
    let mut terms = Accumulator::default();
    for (charge, weights) in generation.into_iter().zip(ANOMALY_WEIGHTS) {
        let weight = weights[column];
        if charge == 0.0 || weight == 0.0 {
            continue;
        }
        let term = weight * (charge / scale).powi(POWERS[column]);
        if term == 0.0 {
            return None;
        }
        terms.add(term);
    }
    let normalized = terms.value();
    // The SM charge assignments contain rounded fractions. Assess their
    // cancellation within each generation and coefficient, so the tolerance
    // never includes a larger independent sector.
    if normalized.abs() <= 6.0 * f64::EPSILON * terms.magnitude {
        Some(Residual::default())
    } else {
        Some(Residual { normalized, scale })
    }
}

fn unmatched_singlets(singlets: &[Singlet]) -> [Vec<f64>; 2] {
    // Both singlet columns have odd degree. Tally the signed multiplicity
    // of each exact magnitude before powering or choosing a scale.
    // Positive f64 bit patterns sort in numerical order.
    let mut multiplicities = BTreeMap::<u64, isize>::new();
    for &[left, right] in singlets {
        for (charge, chirality) in [(left, 1), (right, -1)] {
            if charge != 0.0 {
                let sign = if charge.is_sign_negative() { -1 } else { 1 };
                *multiplicities.entry(charge.abs().to_bits()).or_default() += chirality * sign;
            }
        }
    }
    let mut charges = [Vec::new(), Vec::new()];
    for (bits, count) in multiplicities.into_iter().rev() {
        charges[usize::from(count < 0)].extend(std::iter::repeat_n(
            f64::from_bits(bits),
            count.unsigned_abs(),
        ));
    }
    charges
}

fn singlet_residual(charges: &[Vec<f64>; 2], power: i32) -> Option<Residual> {
    let [positive, negative] = charges;
    let count = positive.len().max(negative.len());
    if count == 0 {
        return Some(Residual::default());
    }
    let scale = positive
        .first()
        .copied()
        .unwrap_or_default()
        .max(negative.first().copied().unwrap_or_default());
    let mut terms = Accumulator::default();
    for i in 0..count {
        let left = positive.get(i).copied().unwrap_or_default();
        let right = negative.get(i).copied().unwrap_or_default();
        // Match opposite terms in descending magnitude. Factoring
        // a³ - b³ preserves the difference of nearly equal charges.
        let delta = (left - right) / scale;
        let term = if power == 3 {
            let a = left / scale;
            let b = right / scale;
            delta * (a * a + a * b + b * b)
        } else {
            delta
        };
        if term == 0.0 {
            return None;
        }
        terms.add(term);
    }
    let normalized = terms.value();
    if normalized != 0.0 && normalized.abs() <= count as f64 * f64::EPSILON * terms.magnitude {
        // A residual below the accumulation error is unresolved.
        return None;
    }
    Some(Residual { normalized, scale })
}

fn combine(sectors: &[Residual], power: i32) -> Option<f64> {
    let scale = sectors
        .iter()
        .filter(|sector| sector.normalized != 0.0)
        .fold(0.0_f64, |max, sector| max.max(sector.scale));
    if scale == 0.0 {
        return Some(0.0);
    }
    let mut terms = Accumulator::default();
    for &Residual {
        normalized,
        scale: sector_scale,
    } in sectors
    {
        if normalized == 0.0 {
            continue;
        }
        let term = (0..power).fold(normalized, |value, _| value * (sector_scale / scale));
        if term == 0.0 {
            return None;
        }
        terms.add(term);
    }
    let normalized = terms.value();
    if normalized == 0.0 {
        return Some(0.0);
    }
    let coefficient = (0..power).fold(normalized, |value, _| value * scale);
    (coefficient.is_finite() && coefficient != 0.0).then_some(coefficient)
}

/// Return (SU3²X, SU2²X, Y²X, YX², X³, grav²X) for all generations,
/// the dark fermion and its spectators. Right-handed fields enter with
/// the opposite chirality sign. T(fundamental) = 1/2.
///
/// None denotes unresolved arithmetic or a nonzero coefficient outside
/// the representable range of f64.
pub fn anomalies(generations: &[Generation; 3], singlets: &[Singlet]) -> [Option<f64>; 6] {
    let charges = unmatched_singlets(singlets);
    std::array::from_fn(|column| {
        let [first, second, third] = generations.map(|row| generation_residual(row, column));
        let dark = if column >= 4 {
            singlet_residual(&charges, POWERS[column])?
        } else {
            Residual::default()
        };
        combine(&[first?, second?, third?, dark], POWERS[column])
    })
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
            let charges = hypercharge_aligned(scale, 2.0 * scale);
            let singlets = [[scale, -2.0 * scale], [-2.0 * scale, scale]];
            assert_eq!(anomalies(&[charges; 3], &singlets), [Some(0.0); 6]);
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
