# LO isovector spin-zero three-pion cuts

The provider `hazma.pseudo_scalar_mediator._three_pion.ThreePionCuts`
implements the SU(2) O(p²) sigma-coordinate source for
`C=isovector*(1,-1,0)`. It uses one common external pion mass, defaulting
to the neutral pion mass, and supports invariant energies through 600 MeV.
This is a restricted tree-level model, without a precision error bound.
It does not cover singlet or octet sources, isospin breaking, rescattering,
higher multiplicities, radiative production or dispersive self-energies.

## Basis and bare vertices

Write `U=(sqrt(F²-phi²)+i tau.phi)/F`, `epsilon=isovector*F/Lambda`,
`s=q²` and `x=(p+ + p-)²`. In the real field order `(a,pi0)`, the
quadratic kernel is

```text
K0 = [[(1+epsilon²)s-ma², -epsilon*s],
      [-epsilon*s,        s-m²]].
```

The four-pion action is
`(phi.dphi)²/(2F²)-m²(phi²)²/(8F²)`. Its off-shell pion vertices are
`V_charged=(x-m²)/F²` and `V_neutral=s/F²`. Gauging the kinetic action
with the derivative source gives the local mediator contact `-epsilon*V`.
In these coordinates, with `k=isovector/Lambda`, the covariant derivatives
are

```text
D_mu phi3 = d_mu phi3 - k*sigma*d_mu a
D_mu sigma = d_mu sigma + k*phi3*d_mu a
D_mu phi1,2 = d_mu phi1,2.
```

They preserve `sigma²+phi²=F²`. Expanding
`[(D_mu sigma)²+(D_mu phi)²]/2` gives the cross term
`k*(d_mu a)*(phi3*d^mu sigma-sigma*d^mu phi3)`. With
`sigma=F-phi²/(2F)+...`, its quadratic term is
`-epsilon*(d_mu a)*(d^mu phi3)` and its cubic term is
`epsilon*(d_mu a)*[(phi²/2)*d^mu phi3-phi3*(phi.d^mu phi)]/F²`.
For the charged state this contracts to
`epsilon*q.(2p0-q)/F²=-epsilon*(x-m²)/F²`. For three neutral pions,
differentiating the three identical fields in
`-epsilon*(d_mu a)*phi3²*(d^mu phi3)/(2F²)` gives
`-epsilon*s/F²`. These contacts fix the sign relative to the pion vertices.
Thus each dimensionless bare column is `b_f=V_f*(-epsilon,1)`.
Neither component contains a pion propagator. The source response must
contract this column with the dressed inverse just once.

An exact tree check is
`e_a^T K0^-1 b_f=epsilon*m²*V_f/det(K0)`, where
`det(K0)=(s-ma²)(s-m²)-epsilon²*m²*s`. The derivative source vanishes
in the chiral limit despite its nonzero bare columns. Exponential pion
coordinates instead give

```text
b_charged = (epsilon*(s+3m²-3x)/(3F²), (3x-s-2m²)/(3F²))
b_neutral = (0, m²/F²).
```

They produce the same tree contraction. A bare resummed cut is coordinate
dependent; these alternative columns cannot replace the sigma columns
inside an already matched inverse. Under the canonical shear
`phi0=pi_c+epsilon*a`, transform the kernel, source and cuts together:
the transformed bare columns are `(0,V_f)`.

## Cut normalization and conditional distributions

The flat Dalitz measure is `dPhi3/(dx dy)=1/(128*pi³*s)`, with
`4m²<=x<=(q-m)²`. At fixed x, the y interval has width
`w=sqrt(lambda(s,x,m²))*sqrt(1-4m²/x)`. Define

```text
I_f = integral dPhi3 V_f²/S_f                 [MeV²]
S_charged=1; S_neutral=3!=6
B_f = I_f/2 * [[epsilon²,-epsilon],[-epsilon,1]] [MeV²].
```

The full positive semidefinite Gram matrix enters `K=K0+i sum_f B_f`
once. Its negative off-diagonal sign for positive epsilon is essential.
Do not add a separate hadronic total width to that inverse. For a raw
response `y=K^-1*(g_chi,0)`, the existing per-pair pseudoscalar
normalization gives channel `sigma*v_Moller=y^dagger B_f y`, in MeV^-2.
It includes neither an extra identity factor nor a Dirac population factor.
This formula describes a matched inverse, not permission to append rates
to an inverse that omits these cuts.

## Matched neutral inverse and stable projections

The private `NeutralPionSystem` extends the exclusive two-cut domain of
ADR-0001 to `0<=q<=600 MeV` with four resolved cuts: photons, dark pairs,
charged three pions and neutral three pions. The kinetic action, relative
signs and bare parameters are unchanged. These four channels are still
exclusive coverage; their sum does not establish inclusive hadronic rates
or yield support for omitted channels.

Define `beta=(I_charged+I_neutral)/2`, `c=s²/(64*pi)` and
`h_c=h_a+epsilon*h_pi`. The pion diagonal and off-diagonal entries are

```text
K_pi,pi = s-m² + i*(c*h_pi²+beta)
K_a,pi  = -epsilon*s + i*(c*h_a*h_pi-epsilon*beta).
```

The source response is the adjugate column
`y=g_chi*(K_pi,pi,-K_a,pi)/det(K)`. Consequently the stable channel
projections are

```text
A_gamma = g_chi*[h_a*(s-m²)+h_pi*epsilon*s+i*beta*h_c]/det(K)
A_3pi   = g_chi*[epsilon*m²-i*c*h_pi*h_c]/det(K)
sigma*v_gamma = c*abs(A_gamma)²
sigma*v_f     = I_f*abs(A_3pi)²/2,  f=charged,neutral.
```

The common photon cut cancels from the photon numerator. The common
three-pion cut cancels from the three-pion numerator, retaining its full
effect in the determinant. Computing either projection from a quadratic
matrix contraction near a cancellation loses the amplitude's small terms.
The implementation combines
`h_c=alpha*(c_gamma+2*isovector)/(2*pi*Lambda)` before multiplying, which
retains the exact canonical contact zero. Above threshold the new
imaginary photon term can lift a real tree-level interference zero.

`three_pion_amplitude(q)` returns the raw common projection `A_3pi` in
MeV^-2. `three_pion_rates(q)` returns both exclusive per-pair rates;
`three_pion` returns the exactly matched cut/marginal/decay provider.
The rate interfaces enforce the incoming threshold, and the three-pion
rates are zero at and below their common-mass threshold. The optical
identity sums the same four cuts once, including the dark elastic term.

## Labeled pion distributions

The common source direction factors out of every conditional distribution.
For a neutral spectator, `E0=(s+m²-x)/(2q)` and its unnormalized density
is `2q*w*V²/(128*pi³*s*S_f)`. For a charged spectator with energy E,
the complementary invariant is `t=s+m²-2qE`; x is uniform about
`x-m²=qE` with width w(t). Integrating its squared vertex analytically
gives `((qE)²+w(t)²/12)/F⁴`.

The implementation uses kinetic energy `u=E-m` and extent
`u_max=(q-3m)(q+m)/(2q)`. Then
`t=4m²+2q(u_max-u)` and
`w(t)²=4q²*u*(2m+u)*2q*(u_max-u)/t`, avoiding invariant subtraction
near threshold. A cosine map smooths the two endpoints of the remaining
deterministic Gauss-Legendre integral.

Each marginal integrates to one. The charged labels are `pi+`, `pi-`,
`pi0`; the neutral labels are `pi0[0]`, `pi0[1]`, `pi0[2]`. Their
quadrature charge counts are `(1,-1,0)` and `(0,0,0)` respectively.
Sum all three labeled folds per event. The neutral cut's Bose factor
never reduces the number of decaying pions. Closed cuts vanish exactly;
closed conditional queries raise and closed event yields return zero.

## Stable decays and approximation

The maintained compiled axial decay fold at transverse fraction zero
has exactly these normalized pion distributions. Reusing it provides
polarized Born V-A pion/muon leptonic cascades, charge-specific e⁺ and
e⁻ yields, flavor-resolved nu+antinu, neutral-pion two-photon decays,
and the existing unpolarized radiative pion/muon photons. Prompt
production radiation and neutral-pion Dalitz decays are excluded.

Following the axial model, every produced pion decays at its production
Lorentz factor with its physical mass:
`E_decay=E_production*m_physical/m_common`. This prevents a physical
charged pion from being sent below its rest mass. The daughter energy
budget shifts by `gamma*(m_physical-m_common)` per pion. This is an
explicit approximation, including in leptonic or deposition applications.
The shared conversion clamps any sub-rest rounding of a valid nonnegative
production kinetic energy to the physical pion mass. Its above-rest
arithmetic is unchanged, preserving the charged-photon rest limit at
the adjacent three-pion opening.
No neutral-pion positron or deposition acceptance card is established
here that would require adding Dalitz decay support.

The bare columns and common-mass external states alone do not establish
uniformly controlled finite-mixing external-pion LSZ or mass corrections.
Exact matrix resummation does not supply those higher-order ingredients.

## Independent numerical checks

`test/pseudo_scalar_mediator/test_three_pion.py` stores independent
adaptive two-invariant Dalitz integrals and first and second pion-energy
moments at `q=3m+0.01`, 420, 450, 500 and 600 MeV, for `m=134.9768`,
`F=92.2` MeV. It also compares the cuts with Hazma's independent adaptive
`ThreeBody` integrator. Representative integrals are

| q [MeV] | I_charged [MeV²] | I_neutral [MeV²] |
| --- | --- | --- |
| 450 | 37.39488105744086 | 55.56253802117233 |
| 600 | 2090.3608447669694 | 2878.773154432731 |

The pin tolerance is `2e-10` relative with no absolute zero floor. The
independent general-purpose integrator allows `3e-8` near threshold
because its scaled bounds lose relative digits. The analytic massless
limit is `I_charged=I_neutral=q⁶/(1536*pi³*F⁴)`; its neutral equality
checks the Bose factor independently. Additional checks cover all pion
labels, energy conservation, pointwise marginal normalization, the
nearest representable open threshold, canonical basis covariance,
the optical identity and the derivative Ward identity.

`test_three_pion_neutral.py` additionally assembles all four cuts from
independent adaptive two-invariant integration and solves the dense
neutral system. It checks both complex channel projections, resolved
rates, the complete optical sum, continuous threshold opening, and a
lifted photon interference zero. A canonical-basis inversion at tiny
common pion mass checks the cancellation-safe hadronic numerator. A
direct production-weighted neutral-photon Dalitz fold checks that channel
conditioning and per-event decay multiplicities agree.
