//! Transverse densities for neutral vector sources producing two mesons or
//! a pseudoscalar and a real photon. Energies and masses are in MeV.
//!
//! The LO currents follow the covariant derivative and the Wess–Zumino–Witten
//! action, respectively. The resonance prescription dresses the isovector,
//! nonstrange isoscalar and strange source directions with the rho, omega
//! and phi poles. Both prescriptions have the same low-energy charge.

use std::f64::consts::PI;

use num_complex::Complex64;

use super::axial_poles::MesonBlock;

#[derive(Clone, Copy, Debug)]
pub struct VectorPole {
    pub mass: f64,
    pub width: f64,
}

impl VectorPole {
    /// Normalize the pole to unit charge at zero momentum. The width
    /// describes the two-charged-pion cut for the rho and is constant above
    /// the lightest radiative threshold for the narrow omega and phi.
    pub(super) fn form_factor(self, q: f64, threshold: f64, rho: bool) -> Complex64 {
        let mass_squared = self.mass * self.mass;
        let s = q * q;
        let width = self.running_width(q, threshold, rho);
        mass_squared / Complex64::new(mass_squared - s, -self.mass * width)
    }

    pub(super) fn running_width(self, q: f64, threshold: f64, rho: bool) -> f64 {
        let s = q * q;
        let mass_squared = self.mass * self.mass;
        if q <= threshold {
            0.0
        } else if rho {
            let ratio = (s - threshold * threshold) / (mass_squared - threshold * threshold);
            self.width * (self.mass / q) * ratio.powf(1.5)
        } else {
            self.width
        }
    }
}

/// The three independent neutral-vector source directions, in the
/// (isovector, nonstrange isoscalar, strange) basis.
#[derive(Clone, Copy, Debug)]
pub struct VectorCurrent {
    pub u: f64,
    pub d: f64,
    pub s: f64,
}

/// Rho, omega and phi parameters for the HLS source prescription.
#[derive(Clone, Copy, Debug)]
pub struct VectorPoles {
    pub rho: VectorPole,
    pub omega: VectorPole,
    pub phi: VectorPole,
    pub charged_pion_mass: f64,
    pub neutral_pion_mass: f64,
}

pub(crate) const VECTOR_POLES: VectorPoles = VectorPoles {
    rho: VectorPole {
        mass: 775.26,
        width: 149.1,
    },
    omega: VectorPole {
        mass: 782.66,
        width: 8.68,
    },
    phi: VectorPole {
        mass: 1019.461,
        width: 4.249,
    },
    charged_pion_mass: 139.57039,
    neutral_pion_mass: 134.9768,
};

#[derive(Clone, Copy, Debug)]
pub enum TwoBody {
    ChargedPions,
    ChargedKaons,
    NeutralKaons,
    PseudoscalarPhoton { generator: [f64; 3] },
}

impl TwoBody {
    /// Construct a radiative channel using the same neutral-meson basis as
    /// the source-longitudinal pole calculation.
    pub fn radiative(index: usize, mesons: &MesonBlock) -> Self {
        Self::PseudoscalarPhoton {
            generator: mesons.generators()[index],
        }
    }

    /// Coefficients of the rho, omega and phi source directions. For a
    /// radiative channel these sum to 3 Tr(G_V Q lambda_P).
    pub fn source_weights(self, current: VectorCurrent) -> [f64; 3] {
        let isovector = 0.5 * (current.u - current.d);
        let nonstrange = 0.5 * (current.u + current.d);
        match self {
            Self::ChargedPions => [2.0 * isovector, 0.0, 0.0],
            Self::ChargedKaons => [isovector, nonstrange, -current.s],
            Self::NeutralKaons => [-isovector, nonstrange, -current.s],
            Self::PseudoscalarPhoton { generator } => {
                let [up, down, strange] = generator;
                [
                    (2.0 * up + down) * isovector,
                    (2.0 * up - down) * nonstrange,
                    -strange * current.s,
                ]
            }
        }
    }

    /// Point-current charge of the chiral channel. Evaluate the kaon
    /// charge differences directly so flavor-equality zeros stay exact.
    pub fn chpt_charge(self, current: VectorCurrent) -> f64 {
        match self {
            Self::ChargedKaons => current.u - current.s,
            Self::NeutralKaons => current.d - current.s,
            _ => self.source_weights(current).into_iter().sum(),
        }
    }

    /// Return the integrated transverse projection in MeV² at energy q.
    ///
    /// A pseudoscalar pair has spin-averaged weight (4 p² / 3) |F|²,
    /// and P gamma has (2 q² p² / 3) |e F / (4 pi² f)|². Multiplying by
    /// two-body phase space p / (4 pi q) gives the formulas below. The
    /// source-longitudinal projection vanishes for both conserved currents.
    pub fn transverse(
        self,
        q: f64,
        mass: f64,
        current: VectorCurrent,
        decay_constant: f64,
        alpha: f64,
        poles: Option<&VectorPoles>,
    ) -> f64 {
        let radiative = matches!(self, Self::PseudoscalarPhoton { .. });
        let threshold = if radiative { mass } else { 2.0 * mass };
        if q <= threshold {
            return 0.0;
        }
        let strength = if let Some(poles) = poles {
            let [rho, omega, phi] = self.source_weights(current);
            [
                (rho, poles.rho, 2.0 * poles.charged_pion_mass, true),
                (omega, poles.omega, poles.neutral_pion_mass, false),
                (phi, poles.phi, poles.neutral_pion_mass, false),
            ]
            .into_iter()
            .filter(|(weight, ..)| *weight != 0.0)
            .map(|(weight, pole, cut, rho)| weight * pole.form_factor(q, cut, rho))
            .sum::<Complex64>()
            .norm_sqr()
        } else {
            self.chpt_charge(current).powi(2)
        };
        if strength == 0.0 {
            return 0.0;
        }
        let ratio = threshold / q;
        let phase = (1.0 - ratio) * (1.0 + ratio);
        if radiative {
            let q_by_f = q / decay_constant;
            q * q * q_by_f * q_by_f * alpha * strength * phase.powi(3) / (192.0 * PI.powi(4))
        } else {
            (q * q) * strength * phase * phase.sqrt() / (24.0 * PI)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_pion_density_matches_the_point_current() {
        let q: f64 = 500.0;
        let mass: f64 = 139.57039;
        let current = VectorCurrent {
            u: 0.2,
            d: -0.1,
            s: 0.7,
        };
        let channel = TwoBody::ChargedPions;
        let beta = (1.0 - 4.0 * (mass / q).powi(2)).sqrt();
        let expected = q.powi(2) * (current.u - current.d).powi(2) * beta.powi(3) / (24.0 * PI);
        // Same normalized two-body integral, with a factored threshold.
        let actual = channel.transverse(q, mass, current, 92.2138, 1.0 / 137.04, None);
        assert!((actual / expected - 1.0).abs() < 3e-15);
        assert_eq!(
            channel.transverse(2.0 * mass, mass, current, 92.2138, 0.0, None),
            0.0
        );
    }

    #[test]
    fn pion_photon_density_matches_the_anomaly_width() {
        let channel = TwoBody::PseudoscalarPhoton {
            generator: [1.0, -1.0, 0.0],
        };
        let current = VectorCurrent {
            u: 0.2,
            d: 0.1,
            s: 1.0,
        };
        let q: f64 = 330.0;
        let mass: f64 = 134.9768;
        let decay_constant: f64 = 92.2138;
        let alpha = 1.0 / 137.04;
        let expected = q.powi(3)
            * alpha
            * (2.0 * current.u + current.d).powi(2)
            * (1.0 - (mass / q).powi(2)).powi(3)
            / (384.0 * decay_constant.powi(2) * PI.powi(4));
        let width = channel.transverse(q, mass, current, decay_constant, alpha, None) / (2.0 * q);
        assert!((width / expected - 1.0).abs() < 3e-15);
    }

    #[test]
    fn chpt_kaon_densities_vanish_when_the_flavor_charges_match() {
        let current = VectorCurrent {
            u: 0.1,
            d: 0.3,
            s: 0.1,
        };
        for (channel, mass, vector) in [
            (TwoBody::ChargedKaons, 493.677, current),
            (
                TwoBody::NeutralKaons,
                497.611,
                VectorCurrent {
                    u: current.d,
                    d: current.u,
                    ..current
                },
            ),
        ] {
            assert_eq!(channel.chpt_charge(vector), 0.0);
            assert_eq!(
                channel.transverse(1100.0, mass, vector, 92.2, 1.0 / 137.04, None),
                0.0
            );
            assert!(
                channel.transverse(
                    1100.0,
                    mass,
                    vector,
                    92.2,
                    1.0 / 137.04,
                    Some(&VECTOR_POLES)
                ) > 0.0
            );
        }
    }

    #[test]
    fn hls_densities_match_the_independent_amplitude_assembly() {
        let mesons = MesonBlock {
            masses: [134.9768, 547.862, 957.78],
            widths: [7.8e-6, 1.31e-3, 0.188],
            mixing_angle: (-15.4_f64).to_radians(),
            decay_constant: 92.2,
        };
        let current = VectorCurrent {
            u: 0.21,
            d: -0.13,
            s: 0.079,
        };

        // Independently assembled HLS amplitudes from the extension note
        // (research commit 3d9c6c7, version3/integrated/ax_xsec.py).
        // All final states use analytic two-body phase space; only
        // floating-point arithmetic in the amplitude construction differs.
        for (channel, q, mass, reference) in [
            (TwoBody::ChargedPions, 780.0, 139.57039, 19851.626508987545),
            (TwoBody::ChargedKaons, 1030.0, 493.677, 3935.789748573116),
            (TwoBody::NeutralKaons, 1030.0, 497.611, 3599.358890657254),
            (
                TwoBody::radiative(0, &mesons),
                780.0,
                mesons.masses[0],
                1536.487039844195,
            ),
            (
                TwoBody::radiative(1, &mesons),
                780.0,
                mesons.masses[1],
                39.79451725749129,
            ),
            (
                TwoBody::radiative(2, &mesons),
                1030.0,
                mesons.masses[2],
                1.7299282368009248,
            ),
        ] {
            let actual = channel.transverse(
                q,
                mass,
                current,
                mesons.decay_constant,
                1.0 / 137.035999,
                Some(&VECTOR_POLES),
            );
            assert!(
                (actual / reference - 1.0).abs() < 3e-14,
                "{channel:?}: {actual} != {reference}"
            );
        }
    }
}
