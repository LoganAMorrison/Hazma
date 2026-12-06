# Complete the missing axial-model hadronic decay kernels

- **Added:** 2026-12-06
- **Source:** `projects/visible-axial-spectra/` Task 16, PR #142 review M2;
  `projects/visible-axial-spectra/learnings/project-retrospective.md` §5
- **Scope:** project
- **Status:** open
- **Triggers / blockers:** spectra or limits requiring polarized pi0-gamma
  mediator decays or RChT charged-three-pion continua and cascades.

## Why

Rate support does not supply normalized stable-product decay kernels. Polarized
`pi0 g` mediator cascades and the RChT charged-three-pion continuum/cascade
kernels remain unavailable. Active open channels therefore refuse affected
inclusive yield requests. The missing phi amplitude has its own rate follow-up;
adding that amplitude alone cannot close these decay-provider gaps.

The existing ChPT cascade is a polarized-muon mass hybrid: common-mass pion
production followed by physical charged-pion decay injects about 2% excess
energy. Its fine-grid threshold e+ bin sum also has an unresolved deficit
(recorded in the project working memory). These issues belong in the same
hadronic decay-kernel validation effort, rather than being mistaken for the
energy-conserving spin-corrected reference generator.

## What

Implement the required normalized polarized decay analyzers, parent marginals
and product kernels with explicit theory/mass conventions. Validate angular
normalization, energy sums, thresholds and differential/bin-count agreement.
Provide an independently checked energy-conserving alternative and diagnose
the fine-bin threshold discrepancy before changing existing regression values.
Keep neutral-pion Dalitz e± and photon-radiation approximations explicitly scoped;
reuse their existing follow-ups rather than hiding omissions as physical zeros.

## Entry points

- `rust/src/kernels/polarized_cascade.rs`
- `rust/src/kernels/axial_yields.rs`
- `hazma/axial_vector_mediator/_model.py`
- `test/axial_vector_mediator/test_cascades.py`
- `projects/visible-axial-spectra/task-notes/task-9-observation-adapters.md`
- `docs/followups/todo/axial-mediator-phi-three-pion-current.md`
- `docs/followups/todo/axial-mediator-pi0-dalitz-positrons.md`
