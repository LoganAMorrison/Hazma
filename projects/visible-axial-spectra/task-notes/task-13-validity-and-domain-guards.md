# Task 13 Validity and domain guards

**Date:** 2026-12-05
**Project:** visible-axial-spectra
**Status:** Complete
**Plan References:** [Task 13](../PLAN.md#task-13-validity-and-domain-guards)
and [channel validity](../references/scope-and-acceptance.md#channel-validity-note-secax-match)
**Related ADRs:** ADR-0003, ADR-0004
**Depends On:** Task 11

## Objective

Declare channel support once and make its model-specific domain visible
through the public Python API without adding amplitudes or decay kernels.

## Implementation

`rust/src/kernels/axial_domains.rs::DOMAINS` declares every source's
threshold, inclusive hard ceiling, quality label, rate availability,
transverse response and separate continuum, primary-line, resolved-photon,
cascade and cascade-radiation kernel support. The PyO3 axial adapter
exports the selected theory's records. The public
`hazma.axial_vector_mediator.domain_declarations` returns immutable
`DomainDeclaration` records.

`AxialVectorMediator.domain_flags` reports coupling/symmetry activity,
kinematic opening, range, mixing and rate support independently, preserving
array shape. Annihilation uses sqrt(s); decay fixes the invariant to the
mediator mass and rejects a supplied annihilation energy. A separate
`extrapolated` flag marks active open ChPT vector point-current evaluations
above 600 MeV. Their warning boundary is independent of hard channel caps.
The quality records identify indicative kaons, order-of-magnitude eta-prime
photons, and qualitative eta-pion-pair descriptions.

Actual rate ceilings, threshold metadata, resonance selection and yield
checks read these declarations. Missing isoscalar-axial transverse
eta-pion-pair contributions have separate unavailable rows; total-rate
and visible-width completeness checks consume those rows while the modeled
per-channel poles and charged box remain available. An RChT-only
`vector_strange` row analogously refuses totals and widths requiring the
unavailable strange-vector phi contribution to charged three pions; the
implemented omega and axial pieces remain available. ChPT is unaffected.
A width override sets only the propagator width. It cannot authorize
unavailable widths,
branching fractions or yield kernels.

`UnsupportedDomainError` inherits from both `HazmaError` and `ValueError`.
It covers unsupported active ranges, the first-order mixing guard,
unmodeled open total contributions and unavailable yield kernels.
Invalid inputs and a singular zero-width pole retain `ValueError`.
The mixing guard remains independent of perturbativity and only binds
rates with an axial dark-matter coupling; equality at 0.1 is allowed.
`PerturbativityWarning` warns at construction and successful parameter
changes when any user coupling exceeds sqrt(4 pi) in magnitude. The bound
is an estimate g^2/(4 pi) > 1, not a new hard physics domain.

Closed and symmetry-inactive sources return exact zeros before range,
mixing and unavailable-yield checks. In particular the spectrum adapters
can enumerate an inactive channel without inventing a normalized yield.
An absent dark coupling also removes the unmodeled mediator-pair source.
A zero modeled rate establishes a zero yield only if no active unmodeled
component is open at that physical invariant energy. Per-channel rates
retain their declared Task 11 contributions; unavailable pieces still
prevent a normalized yield.

## Verification

The integration base is the exact Task 12 review head
`09ae08943fef93886aa0d04a380b6cd33e7afc39`, including exact rational anomaly
certification and the final Task 11 source-activity, kaon-cancellation and
missing-phi guards. UV source, tests, manifest, lockfile and Task 12 evidence
are unchanged from that base. Both UV and domain APIs and documentation
are retained. The Task 12 squash `b99b799ea98d8c0970a9f59e0ab029a9f1d8f677`
has the identical tree `209c00d73675ab81c53eeb5c67b3d2c51505d46d` as this
integration base. The squash-based PR and original integration receipt
therefore refer to the same source tree.

The extension was rebuilt with `test-probes` in an isolated environment.
Imports resolve inside this checkout, and public runtime annotations
resolve. All environments, build caches and detailed logs are held in
private scratch outside the checkout.

```sh
python -m pytest -n 0 -q test/axial_vector_mediator
```

The focused review-response run reported:

```text
403 passed, 8 warnings in 17.65s
```

It includes the unchanged upstream model tests, all 28 UV tests and the
domain tests. The
ChPT vector three-pion declaration uses the common pion mass; the RChT
declaration retains the physical charged-pion threshold.

The complete gate uses two pytest workers and an isolated Cargo target:

```sh
scripts/agents/preflight.sh \
  --paths "hazma/axial_vector_mediator hazma/hazma_errors.py test/axial_vector_mediator" \
  --md "CHANGELOG.md projects/visible-axial-spectra/PLAN.md projects/visible-axial-spectra/task-notes/README.md projects/visible-axial-spectra/task-notes/task-13-validity-and-domain-guards.md"
```

The final public-path review-response gate passed on the frozen source,
with matching before/after source and test hashes. Its exact receipt is:

```text
3320 passed, 16 skipped, 12 warnings, 127 subtests passed in 100.68s (0:01:40)
```

This response changes only Python gating, tests and documentation. Rust
sources are unchanged, so the existing rebuilt `test-probes` extension
serves this verification without another rebuild.

The dedicated
tests cover every declaration's threshold and cap, shaped arrays, each
quality caveat, each user coupling's perturbativity warning, the mixing
boundary and vector-dark-matter bypass, rest-frame yield stages, boosted
decays with lab energy above the cap, and width overrides. Existing axial
suites pin the unchanged amplitudes and yield kernels.

## Review response

- **Round 1 F1 accepted:** continuum and resolved-photon zero shortcuts
  refuse an active open missing contribution even when modeled rate pieces
  vanish. Per-channel rates retain their declared Task 11 scope.
- **Round 2 F1 accepted:** all five public `rest_frame_*` APIs reach the
  shared per-channel missing-source guard before filtering zero modeled
  rates. Public `spectrum_funcs` and `positron_spectrum_funcs` wrap the
  inherited functions with the same guard before their early-outs. The
  existing `e_gams` keyword, scalar/array shapes and known zeros are retained.
  This adds no rate evaluations and does not impose a new rest-frame
  condition for `v v`, which is outside the public final-state function list.
  Actual public-path tests cover both missing-source families, an unrelated
  nonzero electron channel, nonzero modeled plus missing phi contributions,
  closed/inactive cases and the unchanged inclusive pair guard.
- **Round 1 F3 not reproduced:** the actual visible-width path excludes
  `g g`. Neutral three-pion decay densities vanish without a support check,
  while the charged ChPT transverse source correctly prevents a width above
  600 MeV. Two direct width-path tests pin these distinctions; no width
  implementation change is needed.
- **Round 1 F5 clarified:** flags describe one source each. Channel and total
  support require every active open component to be supported; yield-stage
  kernel availability is an additional requirement.
- **Round 1 F8 reconciled:** the recorded integration base and Task 12 squash
  have the identical tree, as recorded above.

## Numerical impact

`python projects/visible-axial-spectra/references/check_public_impact.py`
compared 164 released photon, positron, neutrino and vector-form-factor
outputs with the saved baseline: bit-for-bit equality and maximum absolute
difference 0.0. Domain work changes acceptance and error reporting, not the
kernels' values. Exact zeros for
closed or inactive sources now precede unsupported-yield checks.

## Handoff

The domain work is integrated over Task 12 and its final Task 11 base.
Both UV and domain API documentation, exports and Rust registration are
present. The table replaces the redundant private hadronic-completeness
helper with equivalent source gates and thresholds. The numerical source
kernels and upstream model tests are unchanged from the verified base.
The orchestrator owns acceptance, commits and the sequential public PR.

The public `annihilation_thresholds` hook retains its modeled-channel
semantics. Unmodeled-only hadronic thresholds remain visible in declarations
and completeness checks but are not additional thermal-partition
breakpoints. Thermal evaluation relies on pointwise total guards when its
nodes cross these openings. Task 14 must update the `v v` declaration and
add the actual mediator-pair threshold with its provider.

Task 16 can generate its support matrix from `domain_declarations`, grouping
by channel and source. A declared rate, a primary line, a zero continuum and
an unavailable decay kernel are different outcomes. Model flags additionally
encode source activity and physical opening; neither a quality caveat nor
a total-width override supplies a missing decay kernel.
