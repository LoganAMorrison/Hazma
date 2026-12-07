# Task 6: Generic immutable source card

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan References:** Task 6 in [PLAN.md](../PLAN.md)
**Related ADRs:** ADR-0001 (coherent-source domain remains restricted)
**Depends On:** Task 1

## Objective

Represent generic source requests without treating unvalidated matching as
an available physical prediction.

## Exit Criteria

- Immutable validated flavor maps and finite real couplings, with explicit
  operator normalization, MeV inputs and matching-prescription metadata.
- Canonical versioned JSON roundtrip and deterministic request fingerprint.
- Five named construction examples and reproducible synthetic JSON cards.
- Focused validation/serialization tests and unchanged released-output audit.

## Inputs Reviewed

- `_rates.py`: existing pseudoscalar non-derivative normalization.
- `hazma/parameters.py`: shared fermion masses and Higgs vev.
- `hazma/form_factors/axial/_sources.py`: immutable-source validation pattern.
- `ADR-0001`: distinction between coherent physical cuts and input metadata.

## Findings

Derivative, gauge and generic flavor metadata do not establish matching.
An inverse-mass prescription cannot select numerical quark masses without
a separate scheme and input choice. A request fingerprint must therefore
retain its prescription rather than assert basis independence.

## Decisions and Implementation Notes

- Copy and complete flavor maps, then expose read-only views. Store explicit
  Q_a entries as an immutable tuple without renormalizing them.
- Include version, normalization and units in canonical serialization.
- Treat theory, representative and width override as requests only.
- Permit finite nonnegative width overrides. Explicit zero is an isolated
  diagnostic request and retains a distinct JSON/fingerprint from `None`
  (computed width). Numerical consumers must guard singular isolated
  responses; this is not a physical total or arbitrary coherent override.
- Keep the class private with no public export or numerical consumer.
- Use shared Hazma masses for Yukawa construction; the other example values
  are explicit synthetic inputs, carrying no physical-validation claim.

### Legacy audit

The experimental pseudoscalar package uses `gpGG`, `gpFF`, an expanded
mixing parameter and obsolete maintained-module imports. Those names do
not define a conversion to the explicit generic gauge operators here.
It remains unchanged and unused. The maintained `_rates` non-derivative
coupling convention is retained; `_neutral` defines the compatible
photon amplitude coefficient `alpha*c_gamma/(2*pi*Lambda)`. Neither is
a general derivative/gluonic matching provider.

## Files Changed

- `_source.py`: validated card, named constructors, JSON and fingerprint.
- `test_source.py`: immutable-input, invalid-input and serialization coverage.
- `references/emit_source_cards.py`, `references/source-card-contract.md` and
  `hazma/pseudo_scalar_mediator/benchmarks/source-*.json`: reproducible
  examples.

## Verification

Verified on base `9b3129cc191e4c0169b45840870ab9bcc0198d04` plus these
additive source-card files, using a local Python 3.13 editable install
with `test-probes`. Both `hazma` and `hazma._core` resolved inside this
worktree, and all six probe submodules were present.

- `uv venv .venv` and
  `uv pip install --python .venv/bin/python -e . --group dev --group lint
  --config-settings build-args='--features test-probes'`: passed.
- `.venv/bin/pytest -n 0 test/pseudo_scalar_mediator/test_source.py -q`:
  134 passed.
- `.venv/bin/pytest -n 0 test/pseudo_scalar_mediator -q`: 248 passed.
- Direct `black --check`, `isort --check-only` and full `ruff check` on
  the new source, test and emitter Python files: passed. Initial style
  findings were fixed before the final checks.
- `PATH="$PWD/.venv/bin:$PATH" scripts/agents/preflight.sh` with
  `--paths` naming those three files, `--tests test/pseudo_scalar_mediator`
  and `--md` naming this note and the source-card contract: passed,
  including all three Rust gates, import smoke and Markdown lint.
  The closing version gate was inapplicable. Full-suite acceptance
  remains part of integration.
- `.venv/bin/python scripts/agents/check_doc_citations.py` with this note
  and the source-card contract: passed, no ambiguous or out-of-range
  citations.
- JSON files exactly match independent constructor calls in the test;
  the emitter regenerates them deterministically. All five emitted files
  remain byte-identical to their frozen hashes after allowing diagnostic
  zero-width metadata. Negative, boolean and nonfinite overrides still fail;
  explicit zero roundtrips distinctly from `None`.

## Numerical Impact

`.venv/bin/python
projects/visible-axial-spectra/references/check_public_impact.py`
matched all 164 recorded released-output samples bit for bit, with maximum
absolute difference 0.0. This private input representation changes no
existing numerical path.

## Integrated preflight

Rebuilt the editable test-probes extension and verified both imports
from the task worktree. Regenerating the five source cards reproduced
their exact committed JSON content.

```sh
scripts/agents/preflight.sh --paths 'hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator' --md 'projects/pseudo-scalar-mediator/task-notes/README.md projects/pseudo-scalar-mediator/task-notes/task-6-generic-source-card.md projects/pseudo-scalar-mediator/references/source-card-contract.md'
```

```text
PASS   pytest                  3806 passed, 16 skipped, 26 warnings, 127 subtests passed in 53.42s
RESULT: PASS
```

## Stale-state sweep

The live status, source contract, regenerated example cards and
individual note agree. Markdown and staged whitespace checks passed.

## Open Questions

Physical basis invariance and generic source matching remain outside this
card-only change. No numerical consumer may infer them from card validity.

## Plan Impact

**Impact Level:** Source-card interface contract.

This additive private contract does not broaden the supported physical
source domain or change released numerical outputs.

## Handoff to Next Task

Use the source-card contract for field definitions. Providers must validate
normalization, matching, Q_a and representative invariance independently,
including anomaly contacts and the selected theory domain. Do not treat
synthetic cards as accepted physical benchmarks.
