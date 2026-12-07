# Pseudoscalar mediator task status

The [plan](../PLAN.md) defines scope, exit criteria, and numerical policy.

## Tasks

| # | Task | Depends on | Status | Task note |
| --- | --- | --- | --- | --- |
| 1 | Leptonic benchmark | Axial project | Complete | [Task 1](task-1-leptonic-benchmark.md) |
| 2 | Coherent neutral amplitudes | 1 | Not started | — |
| 3 | Hadronic rates and yields | 2 | Not started | — |
| 4 | Mediator-pair production and decay | 1, 3 | Not started | — |
| 5 | Model, observation interfaces and closeout | 2, 3, 4 | Not started | — |

## Numerical impact so far

Task 1 matches 164 legacy public-output samples bit for bit. See the
[task note](task-1-leptonic-benchmark.md) for the benchmark evidence.

## Handoff

Implement the coherent neutral propagator for Task 2. Carry forward the
per-pair spin normalization from the leptonic benchmark and account for
each final-state cut once.
