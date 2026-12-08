# Task 4: Mediator-pair production and decay

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan References:** Task 4, Mediator-pair production and decay
**Related ADRs:** None introduced
**Depends On:** Tasks 1 and 3

## Objective

Establish the coherent pure-pseudoscalar Dirac annihilation rate to two
identical on-shell mediators and a bounded two-decay photon yield.

## Exit Criteria

- Derive both exchange diagrams, their interference and phase-space factors.
- Pin incoming, outgoing and coincident threshold limits against independent
  external spin sums and angular quadrature.
- Verify scalar and array behavior, invalid inputs and on-shell boosts.
- Check isotropic decay in flight and inclusive two-decay multiplicities on
  a separate pair-open benchmark.
- Declare the narrow-width domain and unsupported higher multiplicities.
- Pass the integrated preflight and reproduce the legacy numerical audit.

## Inputs Reviewed

- Project plan, Task 4 and its ordered dependencies.
- [Per-pair rate convention](../../visible-axial-spectra/adrs/ADR-0005-rates-per-pair-in-sigma-v-moller.md).
- `hazma/spectra/boost.py`, for isotropic boost conventions.
- `projects/_template/task-notes/_template.md`.
- Explicit Dirac spinors and two-body phase space derived below.

## Findings

The interaction is `L_int = -i g_chi a chibar gamma5 chi`, with real
dimensionless `g_chi`. This private channel contains coherent fermion
t/u exchange. It contains no cubic mediator vertex, CP-even Yukawa,
mixed external meson state or three-mediator final state. Masses and CM
energies use MeV; cross sections and per-pair Møller rates use MeV^-2.

Let `E=sqrt(s)/2`, `p=sqrt(E^2-m_chi^2)`, `k=sqrt(E^2-m_a^2)`,
`A=s/2-m_a^2`, `B=2pk` and `z=cos(theta)`. The propagator denominators
are `D_t=-A+Bz` and `D_u=-A-Bz`. The external Dirac equations reduce
the coherent amplitude, up to a common phase, to

```text
M = g_chi^2 (1/D_t - 1/D_u) vbar slash(k1) u.

<|M|^2> = 8 g_chi^4 s p^2 k^4 z^2 (1-beta_chi^2 z^2)
          / (A^2-4p^2k^2z^2)^2.
```

The spin average divides by four incoming spin states. Integrating over
the full angular range includes the identical-aa final-state factor
`1/2!`, giving

```text
sigma v_Moller = beta_a/(32 pi s) integral_{-1}^{1} <|M|^2> dz.
v_Moller = 2 beta_chi; sigma = (sigma v_Moller)/(2 beta_chi).
```

No dark-matter population factor is applied in these per-pair quantities.
The incoming s-wave coefficient vanishes. With `q=m_a/m_chi<1`,

```text
sigma v_Moller = b v_Moller^2 + O(v_Moller^4)
b = g_chi^4 (1-q^2)^(5/2) / [24 pi m_chi^2 (2-q^2)^4].
```

At the outgoing threshold with `m_a>m_chi`, put
`r0=1-m_chi^2/m_a^2`. The leading rate is
`g_chi^4 r0 (1/3-r0/5) beta_a^5/(2 pi m_a^2)`.
At coincident masses it is `g_chi^4 beta^7/(6 pi m_chi^2)`.
The implementation preserves these cancellations with a positive small-x
series for the angular integral and a closed expression away from x=0,
where `x=4 beta_chi^2 beta_a^2/(1+beta_a^2)^2`.
The series uses 64 terms for `x<1/2`; the closed expression retains the
mass complements `eta_j=(2m_j/sqrt(s))^2` independently of rounded speeds:

```text
1-x = [eta_a^2 + 4 beta_a^2 eta_chi]/(1+beta_a^2)^2
atanh(sqrt(x)) = log(1+sqrt(x)) - log(1-x)/2.
```

These positive complements remain resolved when a speed or x rounds to
unity. Computing `eta_chi/(1-x)` directly also avoids an overflowing
intermediate reciprocal in the angular integral.

## Decisions and Implementation Notes

All rate arguments broadcast; scalar arguments return floats. Both masses
must be positive and inputs finite and real. The physical open domain is
`sqrt(s)>2 max(m_chi,m_a)`; exact thresholds, closed channels and zero
coupling give zero rate and cross section. Zero masses and an underflowed
collinear complement are rejected explicitly. The on-shell boost helper
separately rejects speeds indistinguishable from unity. Cross sections
use the same float64 input values for both the rate and incoming speed,
including when callers supply float32 arrays.

The original pair-open card is `m_chi=147 MeV`, `m_a=112 MeV`,
`g_chi=0.31`, with the photon-box example at `sqrt(s)=310 MeV`.
It satisfies `m_a<m_chi<1.5m_a` and closes 3a at this CM energy:
`310 MeV<3m_a=336 MeV`. Additional cards with masses `(80,170)` and
`(100,100)` MeV probe outgoing and coincident thresholds, respectively;
they are mathematical checks of this exclusive channel.

Each mediator has energy `sqrt(s)/2` and speed
`beta_a=sqrt(1-4m_a^2/s)`. Its rest-frame decay is isotropic even when
production is anisotropic. `photon_line_box` evaluates the stable-photon
box from the known on-shell energy and mass for `a -> gamma gamma`:

```text
E_- = sqrt(s) (1-beta_a)/4; E_+ = sqrt(s) (1+beta_a)/4
E_- = m_a^2/[sqrt(s) (1+beta_a)] (stable rationalized form)
E_+-E_- = sqrt(s) beta_a/2
dN_gamma/dE = 4 BR_gg/(E_+-E_-) inside the box
integral dN_gamma = 4 BR_gg
integral E dN_gamma = sqrt(s) BR_gg.
```

The endpoint values have zero measure and are excluded. Retaining the
known energy avoids reconstructing gamma from a rounded speed at high
boost. The shared spectrum boost helpers are unchanged.
At exact pair threshold the yield is a delta line, so this pointwise box
function raises an error. Its example `BR_gg=0.37` is a test weight,
giving 1.48 photons and 114.7 MeV of photon energy per pair. The final
public model must supply the physical decay branching fraction from its
complete width bookkeeping. Inclusive yields weight each decay linearly
by its branching fraction; a squared branching fraction would describe a
different, exclusive event probability.

General continuum integration remains the seam
`2 sum_j BR_j boost(F_j)`, where each single-decay spectrum `F_j` includes
its own stable-particle multiplicities. Existing `make_boost_function`
or `dnde_boost_array` can provide that boost once supported rest-frame
decay spectra are established. This task does not claim those continuum
yields are integrated into the model.

Factorized decay yields require `Gamma_a/m_a << 1` and a pair-threshold
excess large compared with the width. Off-shell threshold smearing needs
a separate calculation. The exclusive rate can be evaluated above 3a
threshold, but a model without that contribution must refuse inclusive
requests at `sqrt(s)>=3m_a`. Width validity and inclusive support guards
remain responsibilities of the final public model.

## Files Changed

- `hazma/pseudo_scalar_mediator/_pair.py`: private production rate, cross
  section, pair kinematics and inclusive photon box.
- `test/pseudo_scalar_mediator/test_pair.py`: independent external-spinor,
  high-precision rate, threshold, shape and yield checks.
- This note: bounded acceptance evidence and remaining integration gates.

## Verification

The checks below tested the review-repair source on committed head
`97f2d15512846a6a8e547a5fa5ce4f632f27a809` plus the uncommitted
pair-only changes, with a worktree-local Python 3.13 editable build
containing `test-probes`. This source state includes the preceding tasks.

```text
pytest -n 0 test/pseudo_scalar_mediator/test_pair.py -q
60 passed

black --check hazma/pseudo_scalar_mediator/_pair.py test/pseudo_scalar_mediator/test_pair.py
2 files would be left unchanged.

isort --check-only hazma/pseudo_scalar_mediator/_pair.py test/pseudo_scalar_mediator/test_pair.py
exit 0

ruff check hazma/pseudo_scalar_mediator/_pair.py test/pseudo_scalar_mediator/test_pair.py
All checks passed!
```

The tests compare explicit NumPy u/v spinors and coherent gamma5 exchange
operators with independent SciPy angular quadrature at `rtol=2e-12`.
Stored rates from independent 60-digit external spinors and angular
quadrature use `rtol=4e-14`, covering the angular-expression switches,
threshold cancellations and relativistic mass ratios. The reviewed
`(sqrt(s),m_chi,m_a,g_chi)=(1000,1e-5,1e-5,0.31)` card now gives
`6.401356841629355e-9 MeV^-2`, matching its independent reference
`6.401356841629354e-9 MeV^-2`. Leading threshold coefficients use `rtol=4e-6` or
`6e-6` to allow their known omitted higher-velocity terms. Box number and
energy integrals use `rtol=2e-14` for floating-point quadrature.
The high-boost box pins both endpoints and their adjacent representable
energies, gives `0.008000000000000002 MeV^-1` at 450 MeV, and integrates
to four photons with 1000 MeV of energy. Float32 cross sections are
bit-for-bit equal to explicit float64 promotion of the same inputs.

The standalone `pair_figure.py --repo <checkout> --output <directory>`
recomputes its independent 60-digit spinor references without importing
saved private artifacts or test helpers. It samples selected pair-open
offsets and all threshold regimes, renders an 800-pixel-wide PNG and a
PDF, and emits a receipt containing HEAD, working-tree status, source
hashes, public inputs and numerical comparisons. Exact-head figure
regeneration and inspection are recorded separately with the PR evidence.

## Numerical impact

```text
python projects/visible-axial-spectra/references/check_public_impact.py
existing_output_samples: 164
maximum_absolute_difference: 0.0
status: unchanged on the recorded grid
```

Only additive private paths are introduced. No shared spectrum helper is
modified. The audit measures the recorded grid rather than every possible
released input.

## Integrated preflight

The editable extension contains `test-probes` and the preceding
three-pion Rust change. The Python package and compiled core both
resolve inside the task worktree. The gate tested the review-repair
source described above; this note records the resulting gate summary.

```sh
scripts/agents/preflight.sh --paths 'hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator' --md 'projects/pseudo-scalar-mediator/task-notes/task-4-mediator-pairs.md'
```

```text
PASS   black --check           hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator
PASS   isort --check-only      0 new (0 pre-existing at b4b664d660b7)
PASS   ruff check              0 new, 3 fixed (0 pre-existing at b4b664d660b7)
PASS   cargo fmt --check       rust/
PASS   cargo clippy            rust/
PASS   cargo test              rust/
PASS   pytest                  3643 passed, 16 skipped, 16 warnings, 127 subtests passed in 50.11s
PASS   import hazma            version 2.4.0
PASS   markdownlint            projects/pseudo-scalar-mediator/task-notes/task-4-mediator-pairs.md
SKIP   version bump            not a closing PR (pass --closing)
PASS   forbidden tokens        none added
RESULT: PASS
```

The legacy audit matched the recorded samples bit for bit after the
repair. The pair PR records the eventual committed source and regenerated
figure; exact-head figure regeneration remains a separate acceptance step.

## Plan impact

The expanded plan maps the historic PS-0 through PS-2 scope to generic
source cards, matched rates, physical yields and release verification.
Task 4 supplies the pure pseudoscalar limit for the later mixed-CP rate
and pair-decay acceptance checks.

## Handoff

Task 5 adds the neutral-pion Dalitz response. Later model integration
uses physical partial widths for pair branching fractions, applies the
narrow-width and inclusive channel guards, and folds the supported
decay continua. Task 7 uses the present pair rate as its pure
pseudoscalar benchmark.
