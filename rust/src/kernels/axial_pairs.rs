//! Identical on-shell Proca pairs from Dirac fermion t/u exchange.
//!
//! The vertex is `γ^μ(g_V + g_A γ₅)`. Rates are `σ v_Møller` per
//! annihilating pair in MeV⁻², including the identical-boson factor 1/2!
//! but no dark-matter population factor. A gauge completion can add scalar
//! exchange; it is absent here. The CP-even scalar bilinear vanishes at
//! initial threshold, so CP-even scalar exchange does not change that limit.

use std::f64::consts::PI;

use num_complex::Complex64;

use super::polarized_cascade::Helicities;
use crate::quad::{Ier, QuadOpts, quad};

type Matrix = [[Complex64; 4]; 4];
const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Masses in MeV and real, dimensionless dark-current couplings.
#[derive(Clone, Copy, Debug)]
pub struct MediatorPair {
    mass: f64,
    mediator: f64,
    vector: f64,
    axial: f64,
}

impl MediatorPair {
    /// Reject nonpositive masses or nonfinite parameters.
    pub fn new(mass: f64, mediator: f64, vector: f64, axial: f64) -> Result<Self, &'static str> {
        if !mass.is_finite() || !mediator.is_finite() || mass <= 0.0 || mediator <= 0.0 {
            return Err("dark-matter and mediator masses must be finite and positive");
        }
        if !vector.is_finite() || !axial.is_finite() {
            return Err("dark-current couplings must be finite");
        }
        Ok(Self {
            mass,
            mediator,
            vector,
            axial,
        })
    }

    /// Threshold reduced density of either mediator along its own flight
    /// direction. Undefined for a closed channel or zero couplings.
    ///
    /// This is exact at `q = 2m`; away from threshold its use requires
    /// `v_Møller << r`, with `r = M²/m²`; near `M = m` it also
    /// requires `v_Møller² << 1-r`. It is not a finite-velocity density.
    pub fn threshold_helicities(self) -> Option<Helicities> {
        if self.mediator >= self.mass {
            return None;
        }
        let scale = self.vector.abs().max(self.axial.abs());
        if scale == 0.0 {
            return None;
        }
        let v2 = (self.vector / scale).powi(2);
        let a2 = (self.axial / scale).powi(2);
        let r = (self.mediator / self.mass).powi(2);
        let gap = (self.mass - self.mediator) * (self.mass + self.mediator) / self.mass.powi(2);
        // Multiplication by r avoids a division by tiny r and normalization
        // by the coupling scale keeps weak currents' fractions well defined.
        let zero = 4.0 * gap * v2 * a2 / (r * (v2 * v2 + a2 * a2) + (8.0 - 6.0 * r) * v2 * a2);
        Some(Helicities {
            plus: (1.0 - zero) / 2.0,
            zero,
            minus: (1.0 - zero) / 2.0,
        })
    }

    fn threshold_rate(self) -> f64 {
        let r = (self.mediator / self.mass).powi(2);
        let gap = (self.mass - self.mediator) * (self.mass + self.mediator) / self.mass.powi(2);
        let mixed = (self.vector * self.axial).powi(2);
        let couplings = self.vector.powi(4)
            + self.axial.powi(4)
            + 8.0 * (self.vector * self.axial / (self.mediator / self.mass)).powi(2)
            - 6.0 * mixed;
        gap * gap.sqrt() * couplings / (4.0 * PI * self.mass.powi(2) * (2.0 - r).powi(2))
    }

    /// Integrate the spin-averaged t/u amplitude over `cos θ ∈ [-1,1]`.
    /// The two-body phase space and identical-particle factor give
    /// `β_V/(32πq²) ∫ dcos θ |M|²`. No division by incoming speed occurs.
    /// Returns zero below either threshold, including `q = 2M`.
    pub fn sigma_v(self, q: f64) -> Result<f64, &'static str> {
        if !q.is_finite() || q <= 0.0 {
            return Err("centre-of-mass energy must be finite and positive");
        }
        if q < 2.0 * self.mass
            || q <= 2.0 * self.mediator
            || (self.vector == 0.0 && self.axial == 0.0)
        {
            return Ok(0.0);
        }
        if q == 2.0 * self.mass {
            return Ok(self.threshold_rate());
        }
        // Dimensionless kinematics avoid large dimensionful intermediate
        // matrix products. The flux restores the sole inverse energy square.
        let energy = 0.5 * q / self.mass;
        let mediator = self.mediator / self.mass;
        let pin = ((q - 2.0 * self.mass) * (q + 2.0 * self.mass)).sqrt() / (2.0 * self.mass);
        let pout =
            ((q - 2.0 * self.mediator) * (q + 2.0 * self.mediator)).sqrt() / (2.0 * self.mass);
        let mut integrand = |cosine| {
            spin_sums(energy, pin, pout, mediator, self.vector, self.axial, cosine)
                .iter()
                .sum::<f64>()
        };
        let opts = QuadOpts {
            epsabs: 0.0,
            epsrel: 1e-9,
            limit: 200,
            points: Some(&[0.0]),
        };
        let result = quad(&mut integrand, -1.0, 1.0, &opts)
            .map_err(|_| "invalid pair integration settings")?;
        if result.ier != Ier::Ok || !result.value.is_finite() {
            return Err("mediator-pair angular integral did not converge");
        }
        Ok((pout / energy) * result.value / (32.0 * PI * q * q))
    }
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Dirac representation, metric (+---).
fn slash(p: [f64; 4]) -> Matrix {
    let [e, x, y, z] = p;
    let c = |real| Complex64::new(real, 0.0);
    [
        [c(e), ZERO, c(-z), Complex64::new(-x, y)],
        [ZERO, c(e), Complex64::new(-x, -y), c(z)],
        [c(z), Complex64::new(x, -y), c(-e), ZERO],
        [Complex64::new(x, y), c(-z), ZERO, c(-e)],
    ]
}

fn vertex(polarization: [f64; 4], vector: f64, axial: f64) -> Matrix {
    let s = slash(polarization);
    // γ₅ interchanges the upper and lower two Dirac components.
    std::array::from_fn(|i| std::array::from_fn(|j| vector * s[i][j] + axial * s[i][(j + 2) % 4]))
}

fn spin_sums(
    energy: f64,
    pin: f64,
    pout: f64,
    mediator: f64,
    vector: f64,
    axial: f64,
    cosine: f64,
) -> [f64; 3] {
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    // For a conserved vector current, subtracting k/M from epsilon_L
    // leaves the full t+u amplitude unchanged by its Ward identities.
    // This avoids large longitudinal components that cancel at small M.
    let (long_time, long_space) = if axial == 0.0 {
        let small = mediator / (energy + pout);
        (-small, small)
    } else {
        (pout / mediator, energy / mediator)
    };
    let pol1 = [
        [0.0, cosine, 0.0, -sine],
        [0.0, 0.0, 1.0, 0.0],
        [long_time, long_space * sine, 0.0, long_space * cosine],
    ];
    let pol2 = [
        pol1[0],
        pol1[1],
        [long_time, -long_space * sine, 0.0, -long_space * cosine],
    ];
    let propagator = |sign: f64| {
        let x = -sign * pout * sine;
        let z = pin - sign * pout * cosine;
        // Sum of squares preserves the nonzero spacelike denominator in
        // the forward direction, without subtracting large Mandelstam terms.
        let denominator = -(1.0 + x * x + z * z);
        let mut numerator = slash([0.0, x, 0.0, z]);
        for (i, row) in numerator.iter_mut().enumerate() {
            row[i] += 1.0;
        }
        numerator.map(|row| row.map(|entry| entry / denominator))
    };
    let t = propagator(1.0);
    let u = propagator(-1.0);
    let root = (energy + 1.0).sqrt();
    let small = pin / root;
    let spinors = [[root, 0.0, small, 0.0], [0.0, root, 0.0, -small]];
    let bars = [[-small, 0.0, -root, 0.0], [0.0, small, 0.0, -root]];
    let mut sum = [0.0; 3];
    for (h, e1) in pol1.into_iter().enumerate() {
        let a = vertex(e1, vector, axial);
        for e2 in pol2 {
            let b = vertex(e2, vector, axial);
            let bt = product(&b, &t);
            let au = product(&a, &u);
            let term_t = product(&bt, &a);
            let term_u = product(&au, &b);
            for left in bars {
                for right in spinors {
                    let mut amplitude = ZERO;
                    for i in 0..4 {
                        for j in 0..4 {
                            amplitude += left[i] * (term_t[i][j] + term_u[i][j]) * right[j];
                        }
                    }
                    sum[h] += amplitude.norm_sqr() / 4.0;
                }
            }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::super::axial_rates::moller_velocity;
    use super::super::vector_xs::sigma_xx_to_vv;
    use super::*;

    fn close(actual: f64, expected: f64, rtol: f64) {
        assert!(
            (actual - expected).abs() <= rtol * expected.abs(),
            "{actual:e} != {expected:e}"
        );
    }

    #[test]
    fn independent_dirac_traces() {
        for line in include_str!("testdata/axial_pairs.csv")
            .lines()
            .filter(|line| !line.starts_with('#'))
        {
            let row: Vec<f64> = line
                .split(',')
                .map(|value| value.parse().unwrap())
                .collect();
            let [q, m, big, vector, axial, expected] = <[f64; 6]>::try_from(&row[..6]).unwrap();
            let pair = MediatorPair::new(m, big, vector, axial).unwrap();
            // Independent trace/Gauss-Legendre evaluation versus explicit
            // spinors/adaptive Kronrod; both integrate to at least 1e-9.
            close(pair.sigma_v(q).unwrap(), expected, 2e-9);
            let energy = q / (2.0 * m);
            let pin = ((q - 2.0 * m) * (q + 2.0 * m)).sqrt() / (2.0 * m);
            let pout = ((q - 2.0 * big) * (q + 2.0 * big)).sqrt() / (2.0 * m);
            let longitudinal = quad(
                &mut |c| spin_sums(energy, pin, pout, big / m, vector, axial, c)[2],
                -1.0,
                1.0,
                &QuadOpts {
                    epsabs: 1e-30,
                    epsrel: 1e-9,
                    ..QuadOpts::default()
                },
            )
            .unwrap()
            .value;
            let fraction = (pout / energy) * longitudinal / (32.0 * PI * q * q) / expected;
            // Absolute errors also cover identically zero threshold fractions.
            assert!((fraction - row[7]).abs() < 2e-9);
            if q == 2.0 * m {
                let helicities = pair.threshold_helicities().unwrap();
                close(helicities.plus, row[6], 1e-12);
                assert!((helicities.zero - row[7]).abs() < 1e-12);
                close(helicities.minus, row[8], 1e-12);
            }
        }
    }

    #[test]
    fn threshold_amplitude_and_helicities() {
        for ratio in [0.001_f64, 0.05, 0.5, 0.75, 0.99, 1.0 - 1e-8] {
            for (vector, axial) in [
                (0.3, 0.0),
                (0.0, 0.7),
                (0.3, -0.7),
                (0.5, 0.5),
                (1e-30, 2e-30),
            ] {
                let pair = MediatorPair::new(100.0, 100.0 * ratio, vector, axial).unwrap();
                let beta = ((1.0 - ratio) * (1.0 + ratio)).sqrt();
                let h = pair.threshold_helicities().unwrap();
                assert!(h.zero >= 0.0 && h.zero < 0.5 && h.plus >= 0.0);
                close(h.plus + h.zero + h.minus, 1.0, 1e-15);
                for cosine in [-1.0, -0.4, 0.0, 0.8, 1.0] {
                    let sums = spin_sums(1.0, 0.0, beta, ratio, vector, axial, cosine);
                    let total: f64 = sums.iter().sum();
                    // At tiny M and nearly equal masses, cancellation of the
                    // longitudinal amplitudes loses a few digits. Absolute
                    // density tolerance tests their vanishing pure limits.
                    assert!((sums[2] / total - h.zero).abs() < 1e-9);
                    close(
                        beta * total / (64.0 * PI * 100.0_f64.powi(2)),
                        pair.sigma_v(200.0).unwrap(),
                        2e-8,
                    );
                }
            }
        }
    }

    #[test]
    fn pure_vector_matches_existing_cross_section() {
        let pair = MediatorPair::new(100.0, 75.0, 0.3, 0.0).unwrap();
        for q in [201.0, 280.0, 500.0, 1000.0] {
            // The pre-existing analytic cross section has a different
            // integration and explicitly divides by the incoming speed.
            close(
                pair.sigma_v(q).unwrap(),
                sigma_xx_to_vv(q, 100.0, 75.0, 0.3) * moller_velocity(q, 100.0),
                2e-10,
            );
        }
    }

    #[test]
    fn conserved_vector_current_is_continuous_for_small_mediator_mass() {
        for ratio in [1e-3, 1e-5, 1e-6, 1e-8] {
            let pair = MediatorPair::new(100.0, 100.0 * ratio, 0.007, 0.0).unwrap();
            let cold = pair.sigma_v(200.0).unwrap();
            let adjacent = f64::from_bits(200.0_f64.to_bits() + 1);
            // The Ward-equivalent basis removes longitudinal cancellation;
            // adjacent energies differ physically only at roundoff scale.
            close(pair.sigma_v(adjacent).unwrap(), cold, 2e-12);
            // A finite beta^2=1e-10 gives an O(1e-10) vector correction.
            close(pair.sigma_v(200.00000001).unwrap(), cold, 2e-10);
        }
    }

    #[test]
    fn secluded_benchmark_and_threshold_continuity() {
        let pair = MediatorPair::new(100.0, 75.0, 0.0, 0.00760666).unwrap();
        let cold = pair.sigma_v(200.0).unwrap();
        // hbar c = 0.1973269804 GeV fm, c = 2.99792458e10 cm/s;
        // multiply a MeV^-2 rate by 1e6 before converting GeV^-2.
        let conversion = 1e6 * (0.1973269804e-13_f64).powi(2) * 2.99792458e10;
        close(cold * conversion, 4.355230826002354e-26, 2e-13);
        close(
            pair.sigma_v(f64::from_bits(200.0_f64.to_bits() + 1))
                .unwrap(),
            cold,
            2e-12,
        );
        assert_eq!(
            pair.threshold_helicities().unwrap(),
            Helicities {
                plus: 0.5,
                zero: 0.0,
                minus: 0.5
            }
        );
    }

    #[test]
    fn thresholds_zero_couplings_and_invalid_inputs() {
        for big in [75.0, 100.0, 110.0] {
            let pair = MediatorPair::new(100.0, big, 0.3, 0.7).unwrap();
            assert_eq!(pair.sigma_v(199.0).unwrap(), 0.0);
            assert_eq!(pair.sigma_v(2.0 * big).unwrap(), 0.0);
            if big >= 100.0 {
                assert_eq!(pair.threshold_helicities(), None);
            }
            assert!(pair.sigma_v(2.0 * big.max(100.0) + 0.001).unwrap() > 0.0);
        }
        let zero = MediatorPair::new(100.0, 75.0, 0.0, 0.0).unwrap();
        assert_eq!(zero.threshold_helicities(), None);
        assert_eq!(zero.sigma_v(200.0).unwrap(), 0.0);
        assert_eq!(zero.sigma_v(300.0).unwrap(), 0.0);
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(MediatorPair::new(invalid, 75.0, 0.3, 0.7).is_err());
            assert!(MediatorPair::new(100.0, invalid, 0.3, 0.7).is_err());
            assert!(zero.sigma_v(invalid).is_err());
        }
        assert!(MediatorPair::new(100.0, 75.0, f64::NAN, 0.7).is_err());
        assert!(MediatorPair::new(100.0, 75.0, 0.3, f64::INFINITY).is_err());
    }
}
