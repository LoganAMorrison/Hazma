//! Single-source declarations for the axial mediator's implemented descriptions.
//!
//! Energies are in MeV. Upper bounds are inclusive; thresholds themselves
//! have zero phase space. Yield bits describe available kernels, including
//! known zero continua, rather than a claim that every product is emitted.

use crate::constants::pdg::{
    MASS_E, MASS_ETA, MASS_ETAP, MASS_K, MASS_K0, MASS_MU, MASS_PI, MASS_PI0, MASS_TAU,
};

pub struct Domain {
    pub theory: &'static str,
    pub channel: &'static str,
    pub source: &'static str,
    pub threshold: f64,
    pub ceiling: Option<f64>,
    pub chpt_warning_above: Option<f64>,
    pub quality: &'static str,
    pub rate: bool,
    pub transverse: bool,
    // Continuum, primary lines, resolved photons, cascade, cascade radiation.
    pub yields: u8,
}

const CONTINUUM: u8 = 1;
const PRIMARY_LINES: u8 = 2;
const RESOLVED_PHOTONS: u8 = 4;
const CASCADE: u8 = 8;
const CASCADE_RESOLVED_PHOTONS: u8 = 16;

pub const DOMAINS: &[Domain] = &[
    Domain {
        theory: "both",
        channel: "e e",
        source: "fermion",
        threshold: 2.0 * MASS_E,
        ceiling: None,
        chpt_warning_above: None,
        quality: "exact",
        rate: true,
        transverse: true,
        yields: CONTINUUM | PRIMARY_LINES | RESOLVED_PHOTONS | CASCADE | CASCADE_RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "mu mu",
        source: "fermion",
        threshold: 2.0 * MASS_MU,
        ceiling: None,
        chpt_warning_above: None,
        quality: "exact",
        rate: true,
        transverse: true,
        yields: CONTINUUM | RESOLVED_PHOTONS | CASCADE | CASCADE_RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "tau tau",
        source: "fermion",
        threshold: 2.0 * MASS_TAU,
        ceiling: None,
        chpt_warning_above: None,
        quality: "exact",
        rate: true,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "both",
        channel: "ve ve",
        source: "fermion",
        threshold: 0.0,
        ceiling: None,
        chpt_warning_above: None,
        quality: "exact",
        rate: true,
        transverse: true,
        yields: CONTINUUM | PRIMARY_LINES | RESOLVED_PHOTONS | CASCADE | CASCADE_RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "vm vm",
        source: "fermion",
        threshold: 0.0,
        ceiling: None,
        chpt_warning_above: None,
        quality: "exact",
        rate: true,
        transverse: true,
        yields: CONTINUUM | PRIMARY_LINES | RESOLVED_PHOTONS | CASCADE | CASCADE_RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "vt vt",
        source: "fermion",
        threshold: 0.0,
        ceiling: None,
        chpt_warning_above: None,
        quality: "exact",
        rate: true,
        transverse: true,
        yields: CONTINUUM | PRIMARY_LINES | RESOLVED_PHOTONS | CASCADE | CASCADE_RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "pi pi",
        source: "vector",
        threshold: 2.0 * MASS_PI,
        ceiling: Some(1000.0),
        chpt_warning_above: Some(600.0),
        quality: "theory",
        rate: true,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "both",
        channel: "k k",
        source: "vector",
        threshold: 2.0 * MASS_K,
        ceiling: Some(1600.0),
        chpt_warning_above: Some(600.0),
        quality: "indicative",
        rate: true,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "both",
        channel: "k0 k0",
        source: "vector",
        threshold: 2.0 * MASS_K0,
        ceiling: Some(1600.0),
        chpt_warning_above: Some(600.0),
        quality: "indicative",
        rate: true,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "both",
        channel: "pi0 g",
        source: "vector",
        threshold: MASS_PI0,
        ceiling: Some(1100.0),
        chpt_warning_above: Some(600.0),
        quality: "theory",
        rate: true,
        transverse: true,
        // C forbids vector-current π⁰γγ prompt emission. The continuum
        // includes π⁰ → γγ only, with the Dalitz mode explicitly omitted.
        yields: CONTINUUM | PRIMARY_LINES | RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "eta g",
        source: "vector",
        threshold: MASS_ETA,
        ceiling: Some(1100.0),
        chpt_warning_above: Some(600.0),
        quality: "theory",
        rate: true,
        transverse: true,
        yields: PRIMARY_LINES,
    },
    Domain {
        theory: "both",
        channel: "etap g",
        source: "vector",
        threshold: MASS_ETAP,
        ceiling: Some(1100.0),
        chpt_warning_above: Some(600.0),
        quality: "order_of_magnitude",
        rate: true,
        transverse: true,
        yields: PRIMARY_LINES,
    },
    Domain {
        theory: "chpt",
        channel: "pi pi pi0",
        source: "vector",
        threshold: 3.0 * MASS_PI0,
        ceiling: Some(1100.0),
        chpt_warning_above: Some(600.0),
        quality: "theory",
        rate: true,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "rcht",
        channel: "pi pi pi0",
        source: "vector",
        threshold: 2.0 * MASS_PI + MASS_PI0,
        ceiling: Some(1100.0),
        chpt_warning_above: None,
        quality: "theory",
        rate: true,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "chpt",
        channel: "pi pi pi0",
        source: "axial",
        threshold: 3.0 * MASS_PI0,
        ceiling: Some(600.0),
        chpt_warning_above: None,
        quality: "lo",
        rate: true,
        transverse: true,
        yields: CONTINUUM | RESOLVED_PHOTONS | CASCADE | CASCADE_RESOLVED_PHOTONS,
    },
    Domain {
        theory: "rcht",
        channel: "pi pi pi0",
        source: "axial",
        threshold: 2.0 * MASS_PI + MASS_PI0,
        ceiling: Some(1600.0),
        chpt_warning_above: None,
        quality: "resonance",
        rate: true,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "chpt",
        channel: "pi0 pi0 pi0",
        source: "axial",
        threshold: 3.0 * MASS_PI0,
        ceiling: Some(600.0),
        chpt_warning_above: None,
        quality: "lo",
        rate: true,
        transverse: false,
        yields: CONTINUUM | RESOLVED_PHOTONS,
    },
    Domain {
        theory: "rcht",
        channel: "pi0 pi0 pi0",
        source: "axial",
        threshold: 3.0 * MASS_PI0,
        ceiling: Some(1600.0),
        chpt_warning_above: None,
        quality: "resonance",
        rate: true,
        transverse: false,
        yields: CONTINUUM | RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "eta pi pi",
        source: "vector",
        threshold: MASS_ETA + 2.0 * MASS_PI,
        ceiling: Some(1600.0),
        chpt_warning_above: Some(600.0),
        quality: "qualitative",
        rate: true,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "both",
        channel: "eta pi pi",
        source: "axial",
        threshold: MASS_ETA + 2.0 * MASS_PI,
        ceiling: Some(1600.0),
        chpt_warning_above: None,
        quality: "qualitative",
        rate: true,
        transverse: false,
        yields: 0,
    },
    Domain {
        theory: "both",
        channel: "eta pi0 pi0",
        source: "axial",
        threshold: MASS_ETA + 2.0 * MASS_PI0,
        ceiling: Some(1600.0),
        chpt_warning_above: None,
        quality: "qualitative",
        rate: true,
        transverse: false,
        yields: 0,
    },
    Domain {
        theory: "both",
        channel: "g g",
        source: "triangle",
        threshold: 0.0,
        ceiling: Some(1600.0),
        chpt_warning_above: None,
        quality: "lo",
        rate: true,
        transverse: false,
        yields: CONTINUUM | PRIMARY_LINES | RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "v v",
        source: "dark",
        threshold: 0.0,
        ceiling: None,
        chpt_warning_above: None,
        quality: "simplified_model",
        rate: true,
        transverse: false,
        yields: CONTINUUM | PRIMARY_LINES | RESOLVED_PHOTONS,
    },
    Domain {
        theory: "both",
        channel: "eta pi pi",
        source: "axial_transverse",
        threshold: MASS_ETA + 2.0 * MASS_PI,
        ceiling: None,
        chpt_warning_above: None,
        quality: "unavailable",
        rate: false,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "both",
        channel: "eta pi0 pi0",
        source: "axial_transverse",
        threshold: MASS_ETA + 2.0 * MASS_PI0,
        ceiling: None,
        chpt_warning_above: None,
        quality: "unavailable",
        rate: false,
        transverse: true,
        yields: 0,
    },
    Domain {
        theory: "rcht",
        channel: "pi pi pi0",
        source: "vector_strange",
        threshold: 2.0 * MASS_PI + MASS_PI0,
        ceiling: None,
        chpt_warning_above: None,
        quality: "unavailable",
        rate: false,
        transverse: true,
        yields: 0,
    },
];

#[cfg(test)]
mod tests {
    use super::DOMAINS;
    use std::collections::BTreeSet;

    #[test]
    fn declarations_have_consistent_domains_and_no_ambiguous_sources() {
        for theory in ["chpt", "rcht"] {
            let mut sources = BTreeSet::new();
            for d in DOMAINS
                .iter()
                .filter(|d| d.theory == "both" || d.theory == theory)
            {
                assert!(sources.insert((d.channel, d.source)));
                assert!(d.threshold.is_finite() && d.threshold >= 0.0);
                if let Some(cap) = d.ceiling {
                    assert!(cap.is_finite() && cap > d.threshold);
                }
                assert_eq!(d.yields & !31, 0);
                if !d.rate {
                    assert_eq!(d.yields, 0);
                }
            }
        }
    }
}
