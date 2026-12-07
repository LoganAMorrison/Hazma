# ADR-0002: Use a common neutral flavor action and exclusive cuts

**Status:** Accepted with Task 8.

## Context

Generic density, derivative and gluonic sources feed the pion, eta and
eta-prime directions as well as a regular photon amplitude. The
[restricted isovector benchmark](ADR-0001-coherent-neutral-source.md)
uses its own two-state action. The sign of a neutral residue relative
to the regular contact matters when the amplitudes interfere.

## Decision

Use one real four-field local action in the order `(a,pi3,eta8,eta0)`.
The kinetic metric, the Hermitian cut matrices, the source vector and
all final-state amplitudes must describe the same field coordinates.
Changing the chiral representative transports the induced quadratic
scalar spurion along with the linear sources. The quadratic action
uses the heavy-gluon coefficient matched at zero momentum. The regular
photon vertex uses the finite charged-fermion triangle.

Assign one owner to each bare final-state cut. For an outgoing amplitude
column `b`, the matrix element is
`B_ij = (1/2) integral dPhi conj(b_i) b_j`, including the corresponding
phase-space symmetry factors. Sum the cuts before inverting. Compute the
complex photon vertex before squaring to preserve interference near a
cancellation. The resolved cuts and inverse obey the optical identity
for the same incoming response. A measured total width would introduce
a second contribution to that denominator and requires a different
physical prescription.

An incoming spin factor belongs to the production rate. It must remain
outside the unit response and the bare amplitudes. Dark elastic cuts
contribute to the inverse and the optical identity. Stable-particle
yields are conditional on a produced channel and use that channel once
in the sum.

## Consequences

The real-axis engine supports ChPT through 1000 MeV and HLS through
1100 MeV, subject to active heavy thresholds and each provider's domain.
These ceilings bound the calculation. Each physical channel requires its
own independently validated amplitude, masses, threshold and yield.
The generalized mode widths are resolved-cut narrow-width estimates.
Broad or overlapping predictions require the coupled inverse, and
physical external-state projections require a documented approximation.

The [flavor action reference](../references/coherent-flavor.md) gives the
field transformations, signed cut conventions and phase-sensitive pins.
The restricted benchmark keeps its two-state coordinates and support.
