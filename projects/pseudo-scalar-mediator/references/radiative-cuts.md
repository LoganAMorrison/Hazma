# Reference: exclusive radiative Gram cuts

**Audience:** neutral-source matching, radiative production and decay-yield
implementations.
**Nature:** Spec and grounded numerical checks.

## Contract and source ownership

The private module `hazma.pseudo_scalar_mediator._radiative` provides
source-independent kinematic cuts and a concrete LO ChPT/HLS bare-vertex
binding. Energies, masses and decay constants use MeV. It does not supply
an inclusive hadronic model or a matched neutral inverse.

Use optical columns `h` and outgoing amputated amplitudes `A=h.conj()`.
After polarization sums the convention is

```text
B_F = (1/2) integral dPhi_F h h†                 [MeV²]
K = K0 + i sum_F B_F                           [MeV²]
y = K^-1 g                                    [MeV^-2]
A_out^T y = h† y
sigma v_Moller = y† B_F y                      [MeV^-2].
```

The last equality uses the pseudoscalar initial spin and flux
normalization of the private neutral provider. Each cut belongs in the
inverse once. Do not add a fixed hadronic width, a meson mixing angle,
a second pseudoscalar propagator, or a Dirac population factor.
For complex rho exchange, conjugating the whole outgoing amplitude to
construct `h` is essential; replacing `h†y` with `h^T y` changes relative
strong phases when `y` is complex.

## Vector plus photon normalization

For the distinguishable final state `V gamma`, the optical column
multiplies `epsilon(e_V,e_gamma,p_V,k)`, with `h` in MeV^-1.
In the parent rest frame only the two crossed transverse polarization
pairs contribute, each with contraction magnitude `(s-mV²)/2`.
The longitudinal vector polarization vanishes. Integrated two-body phase
space is `(s-mV²)/(8 pi s)`, so

```text
B_Vgamma = (s-mV²)³ h h†/(32 pi s),  q>mV
Gamma_single_field = B_11/q.
```

There is no photon identity factor. The cut opens as `(q-mV)^3` and is
exactly zero at or below threshold. The implementation subtracts masses
before multiplying to retain the nearest representable opening.
`vector_gamma_energies` returns the prompt photon line and vector energy;
the vector has a transverse spin density. Its decay spectra require a
polarization-aware fold and are not provided by this module.

With `<X>=2Tr(X)`, `Q=diag(2,-1,-1)/3`, `Nc=3`, and `alpha_g=g²/(4pi)`,

```text
h_V = Nc e g/(4pi²) <d T_V Q>
T_omega = diag(1,1,0)/2
T_phi = diag(0,0,1)/sqrt(2).
```

This gives the V-gamma width normalization of
[Balkin et al., section 5.1, Eq. (56)](https://arxiv.org/html/2506.15637v2#S5.SS1),
corresponding to Eq. (5.2) in section-numbered notation.
Only omega and phi are separate vector-photon channels. Rho exchange
belongs to the exclusive pi+ pi- gamma continuum.

## Differential pi+ pi- gamma phase space

Write `t=(p+ + p-)²`, `beta=sqrt(1-4m²/t)`, and let `z` be the pi+ versus
photon angle cosine in the dipion rest frame. Both charged pions have
mass `m`; the photon is massless. The optical column `h(q,t,z)`, in
MeV^-3, multiplies `epsilon(e_gamma,k,p+,p-)`. Independently summing the
two photon polarizations gives

```text
sum |epsilon(e_gamma,k,p+,p-)|² = (s-t)² t beta² (1-z²)/16
dPhi3/(dt dz) = (s-t) beta/(256 pi³ s)
dB/(dt dz) = (s-t)³ t beta³ (1-z²) h h†/(8192 pi³ s).
```

Integration covers `4m²<t<s` and `-1<z<1`. The two charges are
distinguishable and require no Bose factor. For constant h, integrating
z gives `(s-t)³ t beta³ h h†/(6144 pi³ s)`.
In the massless limit the total is `q^8 h h†/(122880 pi³)`.
For positive m and a regular nonzero soft amplitude the opening is
`(q-2m)^(11/2)`: the photon contributes its cubic soft factor and pion
P-wave phase space supplies the remaining three half powers.

The deterministic integral uses 96 Gauss-Legendre nodes per coordinate
and a cosine map in t. Endpoint factors are evaluated using
`span=(q-2m)(q+2m)`, `t=4m²+span*x`, `s-t=span*(1-x)` and
`beta²=span*x/t`. The generated invariant is capped at the rounded
`q²` if its computed value exceeds the endpoint. The factored gap
and phase-space measure retain the nearest open threshold. Check
quadrature convergence for the callback's momentum dependence.

## Concrete bare ChPT/HLS binding

`ChiralRadiativeVertices.flavor_columns[j]` is the real diagonal vector
`d_j=(du,dd,ds)` in MeV^-1 defined by

```text
P_tilde/f = sum_j diag(d_j) phi_j.
```

A bare neutral-pion field has `d_pi=(1,-1,0)/(2f)` and a bare octet
field has `d_eta8=(1,1,-2)/(2sqrt(3)f)`. In the convention
`L_source=(partial a/f_a) qbar c_q gamma gamma5 q`, the direct derivative
column is `d_a=c_q/f_a`. If a source card defines the derivative operator
with an extra factor of 1/2, convert its coefficient accordingly.
No physical ALP matrix T_a, mass-pole mixing coefficient or resummed
propagator belongs in `d_a`. The same paper convention has the positive
kinetic entry `K_ai=(f/f_a)<T_i c_q>`; its source sign differs from the
restricted benchmark's negative `K_a,pi=-epsilon*s`. Identifying their
source coefficients requires an explicit sign/field convention conversion.
An isolated two-field test sets `d_a=epsilon*d_pi` and positive
`K_a,pi=epsilon*s`, and verifies that the common-cut resummed projection
is proportional to `-epsilon*m_pi²/det(K)`, including cancellation at
zero neutral mass. This checks the declared convention, not a generic
source match.

The outgoing coefficient, using `T_+=E12/sqrt(2)` and `T_-=T_+^T`, is

```text
A = Nc e/(4pi²) * [du/(3f²)
    + g² (4du+2dd) BW(t)/3
    + g² (du-dd) (BW(u)+BW(v))/3]
u = m²+(s-t)(1-beta*z)/2
v = m²+(s-t)(1+beta*z)/2.
```

These are the anomalous contact, neutral-rho and two crossed charged-rho
terms. The crossed terms vanish for an isoscalar u/d column; they cannot
be dropped for a general neutral source. The strange component vanishes
by the flavor traces. This expression is obtained from the unsimplified
matrix sums in
[Balkin et al., section 5.2, Eqs. (59)-(65)](https://arxiv.org/html/2506.15637v2#S5.SS2)
(the differential amplitude relations in section-numbered Eqs. (5.6)-(5.11)).
The three-flavor WZW and field-redefinition context is also discussed by
[Bai et al.](https://arxiv.org/abs/2505.24822).

The model uses unit vertex form factors, `g=sqrt(12pi)`, physical vector
masses, and one common physical charged-pion mass for all rho widths.
The existing `gamma_p` P-wave running-width helper gives

```text
Gamma_rho(x)=Gamma_rho * sqrt(x)/m_rho * [beta(x)/beta(m_rho²)]³
BW(x)=1/[x-m_rho²+i sqrt(x) Gamma_rho(x)].
```

Below the two-pion threshold the absorptive width vanishes. This is a
specified running-width approximation; it omits the Gounaris-Sakurai
real dispersive correction and is not an exact reproduction of the
paper's modified rho prescription. `pion_amplitude` returns this outgoing
A; `pion_form_factor` returns its full conjugate for the Gram functions.
The universal-mass soft limit `m_rho²=2g²f²` recovers the independently
normalized WZW coefficients `-e/(4pi²f³)` for pi0 and
`-e/(4sqrt(3)pi²f³)` for eta8, fixing contact/exchange signs.
The zero-width diagnostic is supported for the pion coefficient at
`q < m_rho`. At equality its bare endpoint can be singular, and
above equality the pole enters the integration region.

The declared binding ends at 1200 MeV and is phenomenological near and
above 1 GeV. It has no precision error bound, and omits higher
resonances, higher chiral orders and photon-contact-induced V-gamma
vertices of relative e²/g². Large photon-only source cards therefore
need additional matching; a zero derivative column is not evidence of
zero physical V-gamma production.

The [flavor three-pion provider](flavor-three-pion.md) uses the same
exponential action. The integration tests pass the matched neutral
columns and the common-mass QCD-only pion projection to the aligned
providers. The separate restricted benchmark uses sigma coordinates.
The combined neutral HLS engine ends at 1100 MeV. Additional active
hadronic cuts, including omega pi pi and multimeson channels, limit
the use of inclusive totals.

## Conditional events and numerical checks

`pipi_gamma_events` returns a labeled energy grid and normalized event
probabilities proportional to `|h†y|² dPhi3`, with all interference
retained. Its photon energies give the primary continuum; its two pion
energy marginals can be folded with physical pion decays. Each label
counts one particle. A common nonzero response scale cancels from the
conditional probabilities. Normalizing the real and imaginary
components before projection keeps both extreme finite scales usable.
Closed channels and zero or invalid normalization raise.
Open-channel amplitude queries enforce the physical Dalitz region,
and closed HLS channels return zero columns. The module does not
implement pion or vector decay spectra, production
FSR additions, or detector folds.

For constant massless h, the normalized photon variable
`x=2E_gamma/q` has density `20x³(1-x)`. Each of the three labeled
energies has mean q/3 and second moment `5q²/42`. Pointwise energy
conservation and the positive-mass pion support are tested, including
the nearest representable opening.

The independent oracle uses unsimplified U(3) trace sums, explicit
four-vector polarization determinants and nested adaptive integration
in photon energy and z. For the bare pi0/eta8 columns, f=92.2 MeV,
alpha=1/137.035999, m=139.57039 MeV and default rho parameters, its
representative Gram entries in MeV² are:

| q [MeV] | B_pi,pi | B_pi,eta8 | B_eta8,eta8 |
| --- | --- | --- | --- |
| 500 | 0.01877849318770116 | 0.01222884060716184 + 0.0002175781127917901 i | 0.0080184901628077 |
| 900 | 43.95737526869905 | 31.81877748722128 + 3.212883656345055 i | 30.38649051684488 |
| 1100 | 460.4101125200024 | 281.7968516423788 + 18.08255676849591 i | 304.5314848508253 |

The focused tests use 3e-8 relative tolerance for these stored integrals,
covering adaptive error estimates and the crossed-rho threshold cusps.
Algebraic polarization/flavor comparisons use roundoff-scale tolerances.
Complex-source projection and real field-basis changes test the Gram
convention. The provider imports only existing primitives; no existing
public function imports it or changes numerical behavior.
