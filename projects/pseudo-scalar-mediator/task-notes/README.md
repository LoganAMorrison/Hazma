# Pseudoscalar mediator task status

The [plan](../PLAN.md) defines scope, exit criteria, and numerical policy.

## Tasks

| # | Task | Depends on | Status | Task note |
| --- | --- | --- | --- | --- |
| 1 | Leptonic benchmark | Axial project | Complete | [Task 1](task-1-leptonic-benchmark.md) |
| 2 | Coherent neutral amplitudes | 1 | Complete | [Task 2](task-2-coherent-neutral-amplitudes.md) |
| 3 | Hadronic rates and yields | 2 | Complete | [Task 3](task-3-hadronic-rates-and-yields.md) |
| 4 | Mediator-pair production and decay | 1, 3 | Complete | [Task 4](task-4-mediator-pairs.md) |
| 5 | Neutral-pion Dalitz spectra | 3 | Complete | [Task 5](task-5-neutral-pion-dalitz.md) |
| 6 | Generic ALP source cards | 1 | Complete | [Task 6](task-6-generic-source-card.md) |
| 7 | Matched elementary and mixed-CP rates | 4, 6 | Complete | [Task 7](task-7-matched-elementary-and-mixed-cp-rates.md) |
| 8 | Coherent flavor and singlet amplitudes | 2, 3, 6, 7 | Complete | [Task 8](task-8-coherent-flavor.md) |
| 9 | Differential hadronic and radiative channels | 3, 8 | Complete | [Task 9](task-9-hadronic-radiative-providers.md) |
| 10 | Public source model and rates | 6–9 | Complete | [Task 10](task-10-source-model-rates.md) |
| 11 | Stable yields and observations | 5, 9, 10 | Complete | [Task 11](task-11-stable-yields.md) |
| 12 | Benchmarks and closeout | 10, 11 | Complete | [Task 12](task-12-benchmarks-and-closeout.md) |

## Numerical impact so far

Tasks 1 through 12 match 164 legacy public-output samples bit for bit.
Task 3 reproduces the coherent response below the three-pion opening.
Its shared decay fix changes axial photon yields at the opening, as
measured in the [changelog](../../../CHANGELOG.md).

## Handoff

The project closed for Hazma 2.5.0. Read the
[retrospective](../learnings/project-retrospective.md) for the
production and observation conventions, support limits and follow-ups.
