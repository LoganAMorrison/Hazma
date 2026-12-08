# LO exponential-coordinate flavor three-pion cuts

`hazma.pseudo_scalar_mediator._flavor_three_pion.FlavorThreePionCuts`
supplies amputated three-pion vertices, their full absorptive Gram matrices,
and coherent production marginals in the real field order
`(a,pi3,eta8,eta0)`. By default it covers `0 <= q <= 600 MeV`, uses one common
external pion mass, and defaults to the external neutral field pi3.
An optional `neutral_pion_vector` projects all external neutral-pion legs
onto a normalized QCD meson combination, as described below.
Setting `allow_lo_extrapolation=True` explicitly extends numerical evaluation
to 1100 MeV. `max_energy` reports the selected ceiling. This leaves the action
and amplitudes unaltered; it is an indicative LO extrapolation for a common
absorptive assembly, not a matched high-energy HLS prediction. In particular,
the even-parity resonance exchanges and their companion contacts are absent.
It does not supply mediator admixture in the external pion, finite-mixing
LSZ corrections, measured eta widths, rescattering, higher-order
counterterms, radiative production or inclusive hadronic totals.
No propagator is included in a bare vertex.

The public chiral-action reference is
[Balkin et al., arXiv:2506.15637v2, sections 3.4 and A.2](https://arxiv.org/html/2506.15637v2#S3.SS4).
Its covariant derivative and mass-spurion construction provide the starting
point. The expressions below are obtained by independently expanding the
specified action; no fitted resonance amplitudes or high-energy form factors
are imported. The normalization here is `f=92.2 MeV`, with
`Tr(Ti Tj)=delta_ij/2` and reversed meson signs relative to that reference.
Its kinetic normalization `f_paper²/8` corresponds to `f_paper=sqrt(2)*f`.

## Action and independent differentiation

Use diagonal real matched spurions A (MeV^-1) and P (dimensionless), with
partonic convention `da A qbar gamma gamma5 q - ia P qbar gamma5 q`.
All three components are ordered u,d,s. Define

```text
Phi = T3 pi3 + T8 eta8 + T0 eta0 + T+ pi+ + T- pi-
T3 = diag(1,-1,0)/2
T8 = diag(1,1,-2)/sqrt(12)
T0 = identity/sqrt(6)
T+ = E12/sqrt(2),  T- = E21/sqrt(2)
U = exp(-2i Phi/f)
DU = dU + i da {A,U}
M(a) = m + i P a + R a² + ...

L = f²/4 Tr(DU DUdagger)
  + f² B0/2 Tr[U M(a)dagger + M(a) Udagger]
  - m0²/2 [eta0 + f G a/sqrt(6)]².
```

The anomaly uses a fixed local G and is quadratic; it supplies no bare
one-a/three-pion contact. The induced scalar spurion R has two a fields
and likewise does not enter the vertices here. These facts do not permit
dropping either term from the common neutral quadratic action.

The terms needed for four-meson and density-source vertices are

```text
L_kin,4 = Tr([Phi,dPhi][Phi,dPhi])/(3 f²)
L_mass,4 = 2 B0 Tr(m Phi⁴)/(3 f²)
L_P,3 = 4 B0 a Tr(P Phi³)/(3 f).
```

The axial term is obtained before using equations of motion:

```text
L_A = i f² da Tr[{A,U} dUdagger - dU {A,Udagger}]/4.
```

Expand both exponentials to third order and differentiate with respect
to the three external fields. For the meson terms sum all 24 field
orderings, including multiplicities for identical fields; for L_P sum all
six. Assign all momenta incoming. Each pair of differentiated fields
contributes `-ki.kj`. The independent test implements these matrix traces
directly, rather than reusing the reduced vertices below.

## Bare vertices and mass scope

Set `s=q²`, `x=(p+ + p-)²`, `mπ²=B0(mu+md)` and
`DA=Au-Ad`, `DP=Pu-Pd`, `Dm=mu-md`. All external pions obey
`pi²=mπ²`; thus `x+y+z=s+3mπ²`. The bare dimensionless columns are

```text
b_+-0 = (
  [DA(s+3mπ²-3x)+B0 DP]/(3f),
  (3x-s-2mπ²)/(3f²),
  B0 Dm/(3 sqrt(3) f²),
  sqrt(2/3) B0 Dm/(3f²)
)

b_000 = (
  B0 DP/f,
  mπ²/f²,
  B0 Dm/(sqrt(3) f²),
  sqrt(2/3) B0 Dm/f²
).
```

The neutral amplitude contains the identical-field vertex multiplicity,
but no phase-space symmetry factor. The relative signs of the density
and axial contacts follow from the same action that gives
`K_a3=-s f DA-f B0 DP`. A width cannot fix these signs.

In exact isospin the eta8 and eta0 entries vanish by G parity. Isoscalar
and strange A/P spurions have no direct three-pion contact. Their possible
effect in a coupled neutral calculation comes through its response and
other specified cuts, not a separately assigned eta branching fraction.
The eta derivative quartics vanish because their generators commute with
the pion subalgebra. Their displayed mass quartics are proportional to
Dm. The strange mass does not occur in these four-field traces.

Omitting `light_masses` selects exact isospin. Providing `(mu,md,ms)`
retains the displayed mass-spurion splitting, and the provider requires
`B0(mu+md)=pion_mass²` to relative rounding tolerance 1e-12. This allows a
shared mass action without an independent fitted pion mass. With nonzero
Dm, the QCD pion acquires eta8/eta0 admixtures; contributions from those
external legs are of the same leading isospin-breaking order as bare
eta→3pi. The optional projection supplies those vertices explicitly.

## Optional external QCD pion projection

Supply a real unit three-vector `neutral_pion_vector=(v3,v8,v0)` in the
QCD meson basis. It defines `N=sum_i v_i T_i=diag(nu,nd,ns)`, with
`Tr(N²)=1/2`. A nonzero eta component requires explicit `light_masses`.
The default `(1,0,0)` exactly recovers the bare-pi3 expressions and pins.
The caller can obtain v from the eigenstate continuously connected to pi3
in the QCD-only mass matrix
`H_ij=4B0 Tr(m T_i T_j)+m0² delta_i0 delta_j0`. Its kinetic metric is the
identity, so Euclidean unit normalization supplies the QCD tree residue.
Do not include a mediator component from a four-state mixed eigenvector.

Replacing each external pi0 generator by N in the differentiated action
gives the following charged-channel entries. Write `tiq=(T_i)_qq` and
`v3=nu-nd`:

```text
b_a = DA v3 (s+3mπ²-3x)/(3f)
    + 2B0[Pu(2nu+nd)+Pd(nu+2nd)]/(3f)

C_i = mu[tiu(3nu+nd)+tid(nu+nd)]
    + md[tiu(nu+nd)+tid(nu+3nd)]
b_i = delta_i3 v3 (3x-s-3mπ²)/(3f²) + 2B0 C_i/(3f²).
```

For three identical projected neutral pions all diagonal generators
commute, and the complete columns reduce to

```text
b_a = 8B0 Tr(P N³)/f
b_i = 16B0 Tr(m T_i N³)/f².
```

No axial or meson derivative vertex remains in that channel. The Bose
factor is still 1/3!, and three projected pions still decay per event.
The same affine-in-x integration and coherent marginal formulas apply.

This is a specified common-mass approximation: phase space and all three
external on-shell conditions retain `mπ²=B0(mu+md)`. The QCD eigenvalue
differs from that mass at second order in mu-md. Exact physical unequal-mass
kinematics and finite mediator mixing require additional matching; passing
an eigenvector alone does not establish those corrections. The projected
amplitudes include the leading QCD isospin admixture without assigning a
fitted eta branching fraction.

An independently traced example uses `m=(2.97,3.03,90)` MeV, `m0=800` MeV,
`B0=134.9768²/6` MeV and `f=92.2` MeV. The unit QCD pion vector is
`(0.99999979062430452,0.00054515858825931554,0.00034864517889756415)`
and its eigenmass is 134.97639546367964 MeV. At q=550 MeV,
x=100000 MeV², with A/P from the numerical example below, the columns are

```text
b_+-0 = (0.26025540154256427, -1.5268128063332169,
         -0.0033828380270599752, -0.0047840554171796600)
b_000 = (0.098859356363248589, 2.1431313981906382,
         -0.010148521380394174, -0.014352179802891226).
```

Tests independently differentiate the full matrix action for arbitrary
normalized N, pin the small-isospin example at 60-digit reference precision,
and integrate its full projected Gram and labeled moments using `ThreeBody`.

## Tree Ward identity and coordinate limitations

For the exact-isospin a/pi3 projection write `eps=f DA` and `d=f B0 DP`.
The tree kernel has `K_a3=-eps*s-d` and `K_33=s-mπ²`. Its source-column
contraction is

```text
e_a^T K^-1 b_f = (eps*mπ²+d) V_f / det K
V_+-0=(x-mπ²)/f²,   V_000=s/f².
```

For a purely derivative source this vanishes in the chiral limit. For
P nonzero it retains the explicit pseudoscalar-density breaking. The
sigma-coordinate columns `V_f*(-eps,1)` produce precisely the same tree
contraction with that quadratic kernel. Their bare Gram matrices differ:
the charged exponential column has two distinct x structures and the
neutral axial contact is zero. Inserting these different cuts into a
resummed inverse is not an exact nonlinear field redefinition. Such a
claim requires the additional local and dispersive terms induced by that
change of variables. The sigma provider remains a separate construction.

A linear representative shear does pass a stronger useful check here.
Under diagonal `A'=A+r`, `P'=P-2mr`, let
`delta_i=2f Tr(T_i r)` and `S=[[1,0],[-delta,I]]`. Then the displayed
bare-pi3 columns obey `b'=S^T b`, including Dm terms, and their cuts obey
`B'=S^T B S`. Transform the quadratic action, source and response as well;
the conditional distributions are invariant under `y'=S^-1 y`. Their
probabilities also remove any finite nonzero common response scale
before squaring.
This linear check does not establish physical external-state covariance
for a nonlinear resummation.

For general projected N with the stipulated common external mass, the
charged column has the explicit residual

```text
b'_+-0 - S^T b_+-0 =
  (-2B0(mu-md)(ru-rd)(nu+nd)/(3f), 0, 0, 0).
```

The neutral residual is zero. For the QCD pion continuously connected to
pi3, `nu+nd` is first order in mu-md, so this charged residual is second
order in isospin breaking. It vanishes for the default pi3 and is explicitly
regression-tested for general N. Thus the common-mass QCD projection is a
leading-isospin approximation, not an exact finite-isospin representative
invariance claim. Exact kinematics, external-state equations of motion and
their matching must be treated together before making that stronger claim.

## Cut normalization and coherent conditioning

Use the flat invariant measure

```text
dPhi3 = dx dy/(128 pi³ s)
4mπ² <= x <= (q-mπ)²
width_y(x) = sqrt(lambda(s,x,mπ²))*sqrt(1-4mπ²/x)
S_+-0=1, S_000=3!=6
I_f,ij = integral dPhi3 b_i* b_j / S_f
B_f = I_f/2.
```

Both I and B have units MeV². B is a positive semidefinite Gram matrix
in the common four-field basis; its signed off-diagonal entries are
retained. Add the complete matrix to the inverse once. With amplitude
`b^T y`, the resolved projection is `y† B y`; no incoming spin factor or
Dirac population convention is supplied by this phase-space provider.
For real columns the distinction between `b* b^T` and `b b†` disappears,
but the coherent response can be complex and is contracted before squaring.

Each conditional density uses `|b(x)^T y|²`, not a sum of squared meson
components. Parameterize the neutral spectator by kinetic energy
`u=E-mπ`, with

```text
u_max=(q-3mπ)(q+mπ)/(2q)
x=4mπ²+2q(u_max-u)
w²=4q² u(2mπ+u) * 2q(u_max-u)/x
dI/dE = w |b^T y|²/(64 pi³ q S_f).
```

At zero pion mass take the last ratio in w² as one. The factorized
expressions remain finite at the nearest representable open threshold.
Write the column as `b=c+d*(x-4mπ²)`. For a charged spectator at energy
E, x is uniform with mean `mπ²+qE` and variance `w²/12`, so its squared
amplitude average is

```text
|c^T y + (qE-3mπ²) d^T y|² + |d^T y|² w²/12.
```

A cosine-mapped 64-node Gauss rule integrates each kinetic-energy
interval. Each of the three labeled marginals integrates to one.
Charged labels are `pi+`, `pi-`, `pi0`; neutral labels are `pi0[0]`,
`pi0[1]`, `pi0[2]`. Sum all three labeled folds per event; the neutral
Bose factor never reduces the number of decaying pions. A closed cut is
zero, and closed or exactly zero-rate conditional queries raise.
This provider returns production distributions, not stable-particle
decay yields or an assumed universal sigma-coordinate decay shape.

## Numerical checks

`test_flavor_three_pion.py` checks the independent matrix-action
differentiation, exact-isospin zeros, signed flavor reversal, representative
shears, tree Ward/sigma overlap and unequal bare resummed cuts. The complete
Gram matrix is compared with Hazma's adaptive two-invariant `ThreeBody`
integrator at 420, 500, 600, 900, 1050 and 1100 MeV. The integration tolerance
is 2e-8 relative and 1e-12 MeV² absolute, allowing adaptive endpoint error on
small signed entries. Positive eigenvalues are tested up to relative
roundoff of 1e-13.
Independent invariant integration checks coherent normalization and first
and second moments of every labeled pion to 2e-9 relative. Tests also cover
the nearest floating-point opening, closed channels, malformed inputs,
scalar/array shapes and undefined zero-rate marginals.

Independent 60-digit invariant integration supplies stored regression pins
for `mπ=134.9768`, `f=92.2`, `B0=mπ²/6`, `m=(2,4,90)` MeV,
`A=(0.0008,-0.0003,0.0004)` MeV^-1,
`P=(0.002,-0.001,0.003)`, and dimensionless test response
`y=(0.7+0.3i,-0.05+0.2i,0.6-0.4i,-0.2+0.1i)`.
The arbitrary normalization of this response makes these projection
integrals `I_y=2y†By` have units MeV²; they are not annihilation rates.

| q [MeV] | I_y,+-0 [MeV²] | I_y,000 [MeV²] | Mean E0 in +-0 [MeV] |
| --- | --- | --- | --- |
| 404.9404 | 1.1768402733952655e-9 | 1.7652603600924911e-9 | 134.980132802494 |
| 450 | 0.03801957420894018 | 0.03403946204543927 | 143.04992328072183 |
| 500 | 0.4359737626700031 | 0.14401954116555416 | 153.6594450805662 |
| 600 | 7.800298786651608 | 0.5580242983873876 | 182.96184231442603 |

The regression tolerance is 3e-10 relative for integrals, with no absolute
zero floor, accommodating binary64 displacement of the closest opening.
The normalized moments use 2e-13 relative. In the massless pure-derivative
limit an independent analytic integral gives
`B_+-0=q⁶ outer((-eps,1,0,0),(-eps,1,0,0))/(9216 pi³ f⁴)` and
`B_000=0`; neither is the sigma-coordinate bare Gram.

The opt-in extrapolation additionally pins all 16 entries of both Gram
matrices and the first two moments of every pion at 900, 1050 and 1100 MeV
against 60-digit integration in `flavor_three_pion_pins.json`. Relative
tolerance 2e-12 checks the numerical evaluation, not the extrapolation's
physical accuracy. For the same synthetic response, representative values
are:

| q [MeV] | I_y,+-0 [MeV²] | I_y,000 [MeV²] | Mean E0 in +-0 [MeV] |
| --- | --- | --- | --- |
| 900 | 519.2609210955691 | 3.050279770087033 | 269.60570310817764 |
| 1050 | 1849.609728289414 | 4.903215816692643 | 310.99578486056445 |
| 1100 | 2662.902280333446 | 5.604317052166795 | 324.63335739603594 |
