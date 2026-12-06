//! Pure numerical kernels.
//!
//! Everything in this module is plain Rust: `fn(f64, ...) -> f64`, no
//! PyO3 types, no GIL. That is `rules.md` rule 3 of the cython-to-rust
//! project — it keeps `cargo test` free of the interpreter and keeps the
//! math readable next to the Cython it replaces. The PyO3 layer lives in
//! [`crate::dispatch`] and the per-domain submodules.
//!
//! One submodule per ported `.pyx`, named for it: [`positron_muon`] is
//! `hazma/spectra/_positron/_muon.pyx`, [`positron_pion`] is
//! `hazma/spectra/_positron/_pion.pyx`, [`photon_muon`] is
//! `hazma/spectra/_photon/_muon.pyx`, [`photon_pion`] is
//! `hazma/spectra/_photon/_pion.pyx`, [`photon_rho`] is
//! `hazma/spectra/_photon/_rho.pyx`, [`neutrino_muon`] is
//! `hazma/spectra/_neutrino/_muon.pyx` and [`neutrino_pion`] is
//! `hazma/spectra/_neutrino/_pion.pyx`. Two modules are the documented
//! exceptions: [`photon_tables`], because the five tabulated photon
//! `.pyx` files were near-copies of one another and port to a single
//! module parameterised by table, mass and line terms; and
//! [`neutrino_flavors`], because the literal transcription of
//! `hazma/spectra/_neutrino/_neutrino.pyx` would be `neutrino_neutrino`.
//! Each says so in its own docs. [`vector_xs`] and [`scalar_xs`] are a
//! third and fourth: they are the two `_c_*_mediator_cross_sections.pyx`,
//! whose literal names would be `c_vector_mediator_cross_sections` and
//! `c_scalar_mediator_cross_sections` and whose `<model>_mediator` halves
//! are already the PyO3 submodules' names.
//! [`scalar_decay_photon`] and [`vector_decay_photon`] are a fifth and
//! sixth of exactly that kind: they are
//! `hazma/{scalar,vector}_mediator/*_mediator_decay_spectrum.pyx`, whose
//! literal names repeat the submodule name the same way.
//!
//! [`mediator_decay_positron`] is a seventh, and the only one that is
//! *one* module for *two* `.pyx`. `scalar_mediator_positron_spec.pyx`
//! and `vector_mediator_positron_spec.pyx` are the same text once the
//! model's name is substituted out — the module's own docs carry the
//! `diff` — so a `scalar_decay_positron`/`vector_decay_positron` pair
//! would be one implementation written twice.
//!
//! [`mediator_tables`] is the only one that is shared *foundation*
//! rather than a port: the four mediator-spectrum `.pyx`
//! repeat one rest-frame-table construction, one memo cache and one set
//! of mode selectors between them, so cython-to-rust Task 6.1 factored
//! those out before Tasks 6.2 and 6.3 built the entry points on top.
//!
//! [`soft_complex`] is the one submodule that is not a `.pyx` at all. It
//! holds the two pieces of C complex arithmetic Cython's `**` operator
//! drags in, which both cross-section modules need and neither owns;
//! cython-to-rust Task 5.2 split it out of `vector_xs` on finding the
//! scalar module reached the identical pair. The two `roundtrip` probes
//! below stay at this level for the opposite reason — they belong to no
//! `.pyx` and to no domain.
//!
//! [`thermal_window`] is the second shared piece between the two
//! cross-section modules: the interval and break points both thermal
//! averages integrate over, built from each model's channel thresholds.
//!
//! [`axial_tensors`], [`axial_three_pi`] and [`axial_poles`] port no
//! `.pyx`: they are the visible-axial-spectra project's kernels, behind
//! `hazma/form_factors/axial/_tensors.py`, `_three_pi.py` and `_poles.py`,
//! and are named for the kernel modules that project's plan lays out. Their
//! oracle is the NumPy implementation in
//! `test/form_factors/axial/axial_oracle.py` rather than the parity corpus.
//! [`axial_rates`], the same project's mediator rates behind
//! `hazma/axial_vector_mediator/`, is pinned instead by the explicit-spinor
//! evaluation in `test/axial_vector_mediator/spinor_oracle.py`.
//! [`polarized_muon`] and [`axial_yields`] are the same model's rest-frame
//! stable-particle yields: the first decays a muon with its spin and the
//! charged pion that feeds it, which no existing `.pyx` did, and the second
//! folds those decays and the photon kernels above with the model's
//! three-pion parent densities. They are pinned by the mediator note's
//! closed-form moments, by Hazma's unpolarized kernels at zero
//! polarization, and by high-precision integrations of their own densities.
//! [`polarized_cascade`] boosts the decays of a mediator with a declared
//! helicity density into the lab through the same decay kernels; it is
//! pinned by its decay matrix, by the isotropic boost, and by the mediator
//! note's three-pion cascade spectra. [`axial_radiation`] gives the same
//! model's resolved prompt photons: exact LO emission for `π⁺π⁻π⁰γ` and
//! the Altarelli–Parisi approximation for lepton pairs. It is pinned by the
//! soft eikonal limit, by the Born spectral functions of
//! [`axial_three_pi`], by the mediator note's restricted LO fractions and by
//! the NumPy Monte Carlo in `test/axial_vector_mediator/radiation_oracle.py`.
//! [`deposition`] folds those cascades' photons and e± with the CMB
//! deposition-efficiency tables, as `TheoryCMB.f_eff` folds annihilation
//! spectra; it is pinned by closed-form box and line folds.

pub mod axial_channels;
pub mod axial_domains;
pub mod axial_hadronic_three_body;

pub mod axial_pairs;
pub mod axial_poles;
pub mod axial_radiation;
pub mod axial_rates;
pub mod axial_tensors;
pub mod axial_three_pi;
pub mod axial_uv;
pub mod axial_yields;
pub mod deposition;
pub mod mediator_decay_positron;
pub mod mediator_tables;
pub mod neutrino_flavors;
pub mod neutrino_muon;
pub mod neutrino_pion;
pub mod photon_muon;
pub mod photon_pion;
pub mod photon_rho;
pub mod photon_tables;
pub mod polarized_cascade;
pub mod polarized_muon;
pub mod positron_muon;
pub mod positron_pion;
pub mod scalar_decay_photon;
pub mod scalar_xs;
pub mod soft_complex;
pub mod thermal_window;
pub mod vector_decay_photon;
pub mod vector_xs;

/// Return `x` unchanged.
///
/// The scaffold's only kernel. It exists so Phase 02 can prove the
/// Python → Rust → Python path end to end before any physics depends on
/// it, and it is deliberately value-preserving so the plumbing tests can
/// assert bit-equality with no tolerance to argue about.
///
/// Identity alone would not prove the Rust code ran — a dispatch layer
/// that returned its argument untouched would pass the same assertion.
/// What proves it is that the array path allocates a *new* array, so the
/// result is never the input object. Phase 02 Task 2.3 asserts that.
#[must_use]
pub fn roundtrip(x: f64) -> f64 {
    x
}

/// Return `x` as three distinguishable flavor components.
///
/// The plumbing probe for the neutrino return shape
/// ([`crate::dispatch::map_flavors`]), which is the one non-uniform shape
/// in hazma's public surface: a 3-tuple for a scalar, a `(3, N)` array for
/// a grid. Like [`roundtrip`] it computes no physics, and like it the
/// point is what a wrong implementation would still pass.
///
/// The three components are deliberately **distinct functions of `x`**
/// rather than three copies of it: with equal rows, a transposed result,
/// a reversed row order or a row written twice would all satisfy a
/// value-by-value assertion. `-x` and `1.0/x` are both exactly
/// reproducible in Python — IEEE negation and division are correctly
/// rounded — so the test still argues about no tolerance.
#[must_use]
pub fn roundtrip_flavors(x: f64) -> [f64; 3] {
    [x, -x, 1.0 / x]
}

#[cfg(test)]
mod tests {
    use super::{roundtrip, roundtrip_flavors};

    #[test]
    fn roundtrip_flavors_rows_are_pairwise_distinguishable() {
        // The property the probe exists for: at a generic argument no two
        // rows collide, so a row permutation cannot pass unnoticed.
        let [electron, muon, tau] = roundtrip_flavors(4.0);
        assert_eq!(electron.to_bits(), 4.0_f64.to_bits());
        assert_eq!(muon.to_bits(), (-4.0_f64).to_bits());
        assert_eq!(tau.to_bits(), 0.25_f64.to_bits());
        assert!(electron != muon && muon != tau && electron != tau);
    }

    #[test]
    fn roundtrip_flavors_is_defined_at_the_non_finite_edges() {
        // Zero and infinity swap under the third row, so both directions
        // of the reciprocal are exercised rather than assumed.
        assert_eq!(roundtrip_flavors(0.0)[2], f64::INFINITY);
        assert_eq!(roundtrip_flavors(-0.0)[2], f64::NEG_INFINITY);
        assert_eq!(
            roundtrip_flavors(f64::INFINITY)[2].to_bits(),
            0.0_f64.to_bits()
        );
        assert!(
            roundtrip_flavors(f64::NAN)
                .iter()
                .all(|value| value.is_nan())
        );
    }

    #[test]
    fn roundtrip_is_the_identity_on_ordinary_values() {
        for x in [0.0, -0.0, 1.0, -1.5, 1e-300, 1e300, f64::MIN_POSITIVE] {
            assert_eq!(roundtrip(x).to_bits(), x.to_bits());
        }
    }

    #[test]
    fn roundtrip_preserves_non_finite_values() {
        assert!(roundtrip(f64::NAN).is_nan());
        assert_eq!(roundtrip(f64::INFINITY), f64::INFINITY);
        assert_eq!(roundtrip(f64::NEG_INFINITY), f64::NEG_INFINITY);
    }
}
