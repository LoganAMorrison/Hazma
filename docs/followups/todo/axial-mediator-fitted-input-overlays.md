# Fit axial-current input overlays with covariance

- **Added:** 2026-12-06
- **Source:** `projects/visible-axial-spectra/PLAN.md`, optional Task 10;
  `projects/visible-axial-spectra/learnings/project-retrospective.md` §5
- **Scope:** project
- **Status:** open
- **Triggers / blockers:** precision predictions needing fitted neutral or
  three-pion inputs beyond the declared LO and RChT descriptions.

## Why

The visible-axial-spectra project ships declared LO/parameterized inputs.
Optional fitted overlays are not required for that project's closure. A
central-value replacement without covariance and provenance would conceal
uncertainty and would not meet the optional task's contract.

## What

Create a follow-on project for caller-selected fitted input cards, with explicit
source conventions, covariance, parameter domains and uncertainty propagation.
Keep the LO reference and tensor contracts available. Validate any moved
spectra and derived limits against independent fit data; do not sum fitted and
LO amplitudes as competing theories.

## Entry points

- `projects/visible-axial-spectra/PLAN.md`, Task 10
- `hazma/form_factors/axial/`
- `projects/visible-axial-spectra/adrs/ADR-0004-one-hadronic-theory-and-declared-channel-coverage.md`

## Risks / open questions

Fit datasets and complete covariance must be available before defining a
public overlay API. General singlet and strange matching remains outside the
LO model's declared coverage.
