# Task 12: Benchmarks and closeout

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan reference:** [Task 12](../PLAN.md#task-12-benchmarks-and-closeout)
**Depends on:** Tasks 10 and 11

## Deliverables

The [model guide](../../../docs/source/pseudo_scalar_mediator.rst)
documents the explicit benchmark constructor and generic source-card
factory. The supported production and decay channels, observation
domains, and declared approximations are tied to the installed model
and its tests. The package includes five reproducible source cards and
the L, C, H and P benchmark cards.

The project closes for Hazma 2.5.0. The changelog records the public
model and spectra and the measured shared axial photon change. The
[retrospective](../learnings/project-retrospective.md) records scope,
numerical decisions, and actionable follow-ups.

## Verification

The closing preflight checks the full Python suite, Rust fmt/clippy/tests,
version, Markdown and import smoke. Sphinx builds HTML and executes the
documented examples. The production wheel is built from the clean source
archive and smoke-tested outside the checkout, including the packaged
cards, the charged-pion neutrino response and neutral-pion Dalitz
positrons. The exact closing PR records the evaluated counts and SHA.

The numerical audit uses the 164 released outputs sampled by the axial
batch. Task 3 records the tested shared boundary separately because its
threshold card is outside that audit grid.
