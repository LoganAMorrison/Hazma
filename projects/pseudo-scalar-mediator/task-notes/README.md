# Pseudoscalar mediator task status

The [plan](../PLAN.md) defines scope, exit criteria, and numerical policy.

## Tasks

| # | Task | Depends on | Status | Task note |
| --- | --- | --- | --- | --- |
| 1 | Leptonic benchmark | Axial project | Complete | [Task 1](task-1-leptonic-benchmark.md) |
| 2 | Coherent neutral amplitudes | 1 | Complete | [Task 2](task-2-coherent-neutral-amplitudes.md) |
| 3 | Hadronic rates and yields | 2 | Not started | — |
| 4 | Mediator-pair production and decay | 1, 3 | Not started | — |
| 5 | Model, observation interfaces and closeout | 2, 3, 4 | Not started | — |

## Numerical impact so far

Tasks 1 and 2 match 164 legacy public-output samples bit for bit. See the
[Task 1 note](task-1-leptonic-benchmark.md) and the
[Task 2 note](task-2-coherent-neutral-amplitudes.md) for benchmark evidence.

## Handoff

Add the charged and neutral three-pion cuts in Task 3. Use the signed
amplitudes and shared propagator in
[ADR-0001](../adrs/ADR-0001-coherent-neutral-source.md).
