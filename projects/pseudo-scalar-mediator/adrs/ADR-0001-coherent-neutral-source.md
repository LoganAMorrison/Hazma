# ADR-0001: A restricted coherent isovector spin-zero source

**Status:** Accepted for the private two-state benchmark.

Task 3 extends this action with the charged and neutral
[three-pion cuts](../references/three-pion-cuts.md) through 600 MeV.
The equations and pole card below describe the two-cut benchmark,
which remains valid below the three-pion opening.

## Decision and domain

Use a real field basis `phi=(a,pi0)` and the derivative source
`(d_mu a)/(2 Lambda) sum_q C_q J5_q^mu`, with
`C=strength*(1,-1,0)`. Fix the pion current convention by
`J5_q^mu=-f lambda_pi,q d^mu pi0`, with `lambda_pi=(1,-1,0)` in
`(u,d,s)` flavor order. The covariant kinetic action is the completed square
`(d_mu a)(d^mu a)/2 + (d_mu pi0-eps*d_mu a)(d^mu pi0-eps*d^mu a)/2`.
Its cross term fixes the relative sign and its square supplies the
`eps^2` term in the leading quadratic action:

```text
eps = strength*f/Lambda
Z = [[1+eps^2, -eps], [-eps, 1]]
M^2 = diag(m_a^2, m_pi^2)
K0(s) = s Z - M^2
```

`eps=+strength*f/Lambda` carries the signed source strength; the matrix
entry is `Z_a,pi=-eps`. `det Z=1` and both kinetic eigenvalues are positive.
All energies use MeV.
The pion mass is a common isospin-limit input, numerically set to the neutral
pion mass on the reference card. There are no singlet, gluon or pseudoscalar
quark-density sources. Treat this declared LO action exactly in the two-state
inverse; that resummation does not provide higher chiral-order accuracy.

For the two-cut benchmark, real-axis support is `0 <= q <= 400 MeV`
and strictly `q < 3 m_pi`.
Annihilation is physical at `q >= 2 m_chi`; its rate is zero below that
threshold. This is an exclusive two-photon benchmark with a dark elastic
cut, not inclusive visible or total-width coverage. It omits three-pion and
radiative hadronic channels, Dalitz decays, electromagnetic higher orders,
dispersive self-energies and perturbative charged-fermion photon triangles.
The elementary charged-lepton couplings are zero in this benchmark, so
charged-lepton self-energy cuts are absent as well. The relative
triangle/contact phase requires a separately matched calculation.
No eta or eta-prime extension, measured-residue fit or precision pion
line-shape claim follows from this benchmark.

## Photon normalization and cut ownership

Define the common photon tensor by
`M(phi_i -> gamma gamma)=h_i epsilon(e1,e2,k1,k2)`, with

```text
h = (alpha*c_gamma/(2*pi*Lambda), alpha/(pi*f))    [MeV^-1]
g = (g_chi, 0)                                  [dimensionless]
```

The two transverse polarization configurations `xy` and `yx` have epsilon
contractions `+/-s/2`; the others vanish. Thus the polarization sum is
`h_i^2 s^2/2`. Integrated massless two-body phase space is `1/(8*pi)`,
the photon identity factor is `1/2`, and decay flux is `1/(2*q)`:

```text
Gamma_gamma(q) = h_i^2*q^3/(64*pi)               [MeV]
B_gamma(s) = s^2*h*h^T/(64*pi)                  [MeV^2]
B_chi(s) = s*beta_chi*g*g^T/(8*pi)              [MeV^2]
beta_chi = sqrt(1-4*m_chi^2/s), zero if closed
K(s) = K0(s) + i*(B_gamma(s)+B_chi(s))
y(s) = K(s)^-1*g                               [MeV^-2]
A_gamma(s) = h^T*y(s)                           [MeV^-3]
sigma*v_Moller(gamma gamma) = s^2*|A_gamma|^2/(64*pi) [MeV^-2]
```

The identical-photon phase-space factor `1/2` counts each final-state
configuration once. A photon count or spectrum per annihilation instead
contains two photons, with line multiplicity `2`; that later yield factor
does not multiply this channel rate or absorptive cut. Below `q=2*m_chi`,
the raw real-axis inverse sets `B_chi=0`, without analytically continuing a
closed-channel imaginary momentum.

The incoming pseudoscalar spin average is `s/2`. The resulting rate is for
one ordered Dirac particle/antiparticle pair; apply no population factor
inside this kernel. The optical identity is
`-Im(g^T*y)=y^dagger*(B_gamma+B_chi)*y`. Dark elastic scattering belongs to
that identity even though it is absent from visible annihilation yields.
Each full Gram cut, including off-diagonal entries, enters `K` exactly once.
Do not combine it with a measured total width or an extra mixing-induced
width. A future resolved channel needs a matched decay amplitude and one
absorptive matrix owner before it can enter this inverse.

A real field change `phi=S phi_new` transforms all objects together:
`K_new=S^T K S`, `h_new=S^T h`, `g_new=S^T g` and
`B_new=S^T B S`. In particular, reversing only the mixing sign while keeping
`h_pi` fixed changes the physical source. A measured positive photon width
does not determine its residue sign relative to the local contact.

## Interference and limiting behavior

The exact photon numerator is

```text
A_gamma = g_chi*[h_a*(s-m_pi^2)+h_pi*s*eps]/det(K).
```

The common photon cut cancels from this numerator; the dark cut is only in
`K_aa`. At one insertion the effective vertex is
`alpha/(2*pi*Lambda)*[c_gamma+2*strength*s/(s-m_pi^2)]`.
The residual pion photon cut must still be retained when comparing the
complex small-mixing limit. For `strength=1, c_gamma=-3`, the exact
amplitude vanishes at `s=3*m_pi^2`, including the stated resummation.
The kernel evaluates this numerator before squaring, avoiding cancellation
in a quadratic cut contraction near the zero.

Zero incoming source or an identically decoupled photon channel gives zero
including a singular pole that cannot feed that channel. The raw source
response rejects a singular zero-width inverse for nonzero source. No
arbitrary regulator or pole mask defines a physical rate.

## Reference card and independent checks

```text
m_chi=40, m_a=320, Lambda=1e6, f=92.2, m_pi=134.9768  [MeV]
g_chi=0.07, strength=1, c_gamma=-3, alpha=1/137.035999
```

These card constants are explicit; library defaults use existing Hazma
constants, which need not equal them. The LO pion photon width is
`7.76276803333443e-6 MeV`. Independent standard-library complex inversion
in GeV, with conversion of rates by `1e-6` and amplitudes by `1e-9`, gives:

| q [MeV] | sigma v [MeV^-2] |
| --- | --- |
| 100 | 1.1367024952034032e-23 |
| 134.9768 (bare pion input) | 1.8601273238952722e-9 |
| 180 | 1.7346171839056372e-23 |
| 233.78667544306284 (interference zero) | zero within floating-point cancellation |
| 270 | 2.2346069685046462e-23 |
| 320 (bare mediator input) | 2.9672651042225e-16 |

`test_neutral.py` pins complex amplitudes as well as these rates, and
independently solves the full field equations with `numpy.linalg.solve`
across the scan and both narrow windows. Away from the exact zero, relative
tolerances range from `2e-11` for stored pins to `2e-10` for cancellations
in the independent solve. The zero must be below `1e-25` of the separately
summed direct and meson intensities. The optical sum uses `3e-13`; the exact
dark threshold uses `2e-7` because its forward imaginary response is about
`1e-16` of the real part and loses relative digits during complex division.
That bound leaves a conservative margin for platform-dependent cancellation;
the independent one-ULP-above-threshold cut and exclusive rate retain
`3e-14` relative tolerance and zero absolute tolerance. These numerical
tolerances are not estimates of hadronic uncertainty.

## Bare parameters, generalized modes and complex poles

Bare masses are not pole locations. The real quadratic-action modes solve
`M^2 v=m_n^2 Z v`, with `v^T Z v=1`. Their mass squares are the roots of

```text
s^2 - [m_a^2+(1+eps^2)*m_pi^2]*s + m_a^2*m_pi^2 = 0.
```

`v^T B_F(m_n^2) v/m_n` is a narrow-mode partial-width approximation, not a
bare diagonal width. The full complex poles instead solve `det K(s)=0`.
For the reference card, continue `sqrt(1-4*m_chi^2/s)` from its positive
real-axis value above threshold into the lower-half-plane outgoing sheet.
Independent 70-digit complex root finding gives:

| Mode | q_pole [MeV] | -2 Im(q_pole) [MeV] |
| --- | --- | --- |
| pion-like | 134.97679987583615 - 0.000003881388231228398 i | 0.000007762776462456796 |
| mediator-like | 319.99999582803923 - 0.030203817049538128 i | 0.060407634099076256 |

The regression samples `Re(q_pole)+(-1,0,1)*Gamma/2` with independently
computed rates. Its `3e-8` tolerance gives a fewfold margin over observed
several-`1e-9` relative rounding differences when binary64 energies and masses
are subtracted across the narrow pion width. The complex roots characterize
this declared leading-cut model; the production interface evaluates
real-axis amplitudes.

## Consequences

The private `NeutralPionSystem` exposes `source_response`, `cut_matrices`
and `inverse_propagator` for later matched channel work. Those amplitudes
and cuts share a fixed basis and channel ownership. Extending hadronic
coverage requires revisiting the support and adding the corresponding cuts;
it cannot merely append positive rates to an unchanged dressed denominator.
The experimental pseudoscalar implementation and the axial Proca-longitudinal
contact are not providers for this propagating spin-zero system.
