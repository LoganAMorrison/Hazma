# Local coherent neutral flavor action

`CoherentFlavorSystem` is a private LO neutral provider in the fixed order
`(a,pi3,eta8,eta0)`. It resolves photons, dark Dirac pairs and charged
lepton pairs. It supplies no inclusive hadronic width, fitted eta/eta-prime
line shape, differential hadronic amplitude or public model. Its real-axis
engine domain is `0 <= q <= 1000 MeV` for the ChPT selection and
`0 <= q <= 1100 MeV` for HLS, below each active heavy-pair threshold.
The HLS extension permits a caller to supply a supported phi-gamma cut;
it does not validate unconditional high-energy ChPT or activate any
hadronic channel. Each physical channel retains its own domain guard.

## Fixed action and field changes

Use `T3=diag(1,-1,0)/2`, `T8=diag(1,1,-2)/sqrt(12)`,
`T0=identity/sqrt(6)` and `U=exp(-2i T.phi/f)`. Generator normalization is
`Tr(T_i T_j)=delta_ij/2`. The meson sign gives the positive pion photon
residue of [ADR-0001](../adrs/ADR-0001-coherent-neutral-source.md).
The light matter masses are the shared `hazma.parameters` masses used
by the elementary matcher; physical meson denominators are not substituted.
Both f and B0 have units MeV. The anomaly mass m0 is an explicit input,
not the physical eta-prime mass.

In the original source-card basis set `A=c_light/(2Lambda)`, `P=g_light`,
`G=C_G(0)/Lambda`, `K=c_gamma/Lambda`. A and G and K have units MeV^-1;
P is dimensionless. The strong local coefficient is
`C_G(0)=c_G-sum_heavy Lambda*g_Q/m_Q`. The mass spurion is
`M(a)=m+i P a+R a²`, with `R=0` in this original linear-density anchor.
It is not an exponential mass-spurion completion.

The action uses the kinetic square from
`f² Tr(DU DUdagger)/4`, `DU=dU+i da {A,U}`, the mass term
`f² B0 Tr[U Mdagger+M Udagger]/2`, and the anomalous potential
`-m0²[eta0+f G a/sqrt(6)]²/2`. Its quadratic matrices are

```text
epsilon_i = 2f Tr(T_i A)
Z = [[1+epsilon.epsilon, -epsilon^T], [-epsilon, identity]]
H_ij = 4B0 Tr(m T_i T_j) + m0² delta_i0 delta_j0
b_i = 2fB0 Tr(P T_i) + m0² fG delta_i0/sqrt(6)
M2 = [[ma0²-2f²B0 Tr R + m0²(fG)²/6, b^T], [b,H]]
K0(s) = s Z-M2.
```

A diagonal rotation d acts as
`A'=A+d`, `P'=P-2m d`, `G'=G-2Tr d`,
`K'=K-12Tr(d Q²)` and `R'=R+2P d-2m d²`.
With `delta_i=2f Tr(T_i d)`, the field change is
`phi_old=S phi_new`, `S=[[1,0],[-delta,identity]]`.
All matrices and vertices transform together: `K'=S^T K S`,
`h'=S^T h`, `B'=S^T B S`.
Resetting R after the rotation changes the quadratic theory.
The provider transports the original action, so no new card parameter
is needed for this induced term.

The invariants are `I=P+2mA`, `S_axial=Tr A+G/2`,
`J=K+12Tr(AQ²)`. Gluon removal uses `d=G Q_a/2`.
The no-mass-mixing representative removes the traceless mass spurion;
singlet mixing generally remains. Numerical inversion uses canonical
coordinates `phi_c=phi-epsilon*a`, then transforms the response back.
This preserves noncanonical metric covariance.

Bare providers can use the following fixed, ready-to-use inputs:

```python
matched = neutral.local_chiral_source
axial = matched.axial                  # A, MeV^-1, (u,d,s)
pseudoscalar = matched.density         # P, dimensionless, (u,d,s)
light_masses = neutral.light_quark_masses  # MeV, (u,d,s)
f = neutral.decay_constant             # MeV
b0 = neutral.condensate                # MeV
pion_mass = (b0 * sum(light_masses[:2])) ** 0.5
hls_columns = neutral.hls_flavor_columns  # MeV^-1, shape (4,3)
```

`local_chiral_source` matches at q=0 using the same requested
representative as the inverse. It is not the q-dependent finite-heavy
matching result. The returned light masses are the action masses; the
common three-pion external mass must satisfy `m_pi²=B0*(mu+md)` when
using that bare action. `scalar_spurion` supplies the transported R
where quadratic matching needs it. These objects describe the selected
exponential coordinates; the internal identity-metric solve does not
change the coordinates expected by a bare provider.

For the paper-positive HLS definition
`P_tilde/f=sum_j diag(d_j) phi_j`, the exact rows are
`d_a=A`, `d_pi3=-T3/f`, `d_eta8=-T8/f`, `d_eta0=-T0/f`.
Only the meson fields are sign-reversed; a is unchanged. The paper's
derivative coefficient is `c_q/f_a=A` (initially `c_f/(2Lambda)` in
the source card), so `d_a=2A` would double the direct term incorrectly.
The isovector Ward limit verifies `d_a+epsilon*d_pi3=0`; using 2A leaves
a spurious term when the pion mass vanishes. The same columns reproduce
the positive pion WZW residue and the local anomaly subtraction.
Under the real field shear they transform as `d_new=S^T d_old`.
They contain no physical ALP mixing coefficient or neutral propagator.

The signed chiral source construction agrees at linear order with
[Balkin et al., equations (1)–(6), (12)–(16), (23)–(29)](https://arxiv.org/abs/2506.15637).
Their meson sign is reversed here, their `f_a=Lambda`,
`beta_q=Lambda*g_q/(2m_q)`, `c_q=c_light/2`,
`c_g=-Lambda*G`, and `c_gamma=-Lambda*K/2`.
The displayed quadratic anchor specifies the higher-power terms used
by this exact inverse; it does not claim higher chiral-order accuracy.

## Photon and cut conventions

For `M_i(gamma gamma)=h_i epsilon(e1,e2,k1,k2)`,

```text
h_mes = alpha/(pi f) (1, 1/sqrt(3), sqrt(8/3))
h_a(q) = alpha K/(2pi) + exact regular charged-fermion triangles
B_gamma,ij = s² h_i* h_j/(64pi).
```

The canonical local photon contact is `alpha J/(2pi)`.
Finite heavy and lepton triangles use the elementary loop provider and
the same signed anomaly subtraction. No free light-quark triangles are
added to the chiral contribution. The distinction between derivative
and mass-basis loops is described by
[Bauer et al., equations (13)–(16), (81)–(87)](https://arxiv.org/abs/2012.12272).
The finite heavy-gluon function is not used to make the quadratic action
depend on q; only its value at zero enters that action.

For a bare final-state column b, the coherent amplitude is `b^T y`.
Consequently `B_ij=(1/2) integral dPhi M_i* M_j` is Hermitian positive
semidefinite. The conjugation is on the first index. With a complex
regular photon vertex, replacing this by `h hdagger` computes a different
interference term. Set `K=K0+i sum B`. The optical identity is
`-Im(gdagger K^-1 g)=y.dagger (sum B) y`.
The photon determinant numerator excludes its own rank-one cut, which
cancels algebraically; the denominator retains every cut once.

`unit_response` returns `K^-1 e_a` in MeV^-2. `source_response` returns
only the pseudoscalar vector `g_p K^-1 e_a`. `photon_vertex` returns
`h^T K^-1 e_a` in MeV^-3. These are raw amplitudes, without incoming
spin averages. The dark cut reuses the mixed-CP Dirac width:
`B_dark,aa=q Gamma_chichi(q)`.
The physical photon rate multiplies its unit-source contraction by
`2*incoming_density/s = g_p²+g_s² beta_chi²`, not by the spin density
itself. It is per distinguishable incoming pair, in MeV^-2, includes
the identical-photon factor and contains no population factor.

Lepton cuts use `g_eff=g_f+m_f c_f/Lambda` and
`B_ff,aa=s beta_f g_eff²/(8pi)`. All closed cuts vanish, including equality
at threshold. Incoming rates vanish below `2mchi` before inversion.
The raw nonzero unit source raises at an undamped singular inverse;
no arbitrary width regulator is supplied. A zero pseudoscalar source
or completely decoupled photon channel returns zero as documented.
Photon decoupling is checked separately at each energy, after cut
validation, using the canonical conditions `h_a=0` and `K[1:,0]=0`.
Where the inverse exists, `K*e_a=K_aa*e_a` gives
`h^T*K^-1*e_a=h_a/K_aa=0`. The observable retains its zero convention at
the decoupled undamped pole; the raw `unit_response` remains singular.
A null or meson-only additional cut does not activate a photon response,
while a genuinely sourced off-diagonal cut is retained in the calculation.

## Cut extension and mode limits

The scoped `additional_cuts` mapping accepts broadcastable finite
Hermitian positive semidefinite matrices of shape `q.shape+(4,4)`.
They are bare matrices with the normalization above. Existing channel
names cannot be overwritten. The caller must establish physical support,
exclusive state ownership and consistent coordinates. Different names
do not authorize counting the same final state twice. No neutral inverse
belongs inside an additional cut.

For stable V-gamma production, a signed bare coefficient column has
units MeV^-1 and cut weight `(s-mV²)^3/(32pi s)` above q=mV.
For pi+pi-gamma, the coefficient of
`epsilon(e_gamma,k,p_plus,p_minus)` has units MeV^-3; integrate its
coherent outer product over three-body phase space. Required HLS vector
and differential hadronic columns are not implemented here.
The existing sigma-coordinate three-pion provider cannot simply be
inserted into this exponential-coordinate resummation; the nonlinear
off-shell/contact pieces require matching. Its accepted projected
theory remains separate.

`projected_isovector_system` selects the existing `NeutralPionSystem`
before any eta/eta-prime cut is constructed. It retains that provider's
domain and exact interference numerator. Full U(3) WZW spectators share
the photon final state and therefore do not decouple exactly merely
because a source is isovector.

`narrow_modes` solves `M2 v=m² Z v`, with `v^T Z v=1`, and gives
`Gamma_F=v.dagger B_F(m²)v/m`. The reported `m-i sum Gamma_F/2` values
are narrow-width estimates, not roots of `det K=0`. Unsupported mode
widths are NaN and explicitly marked by `in_domain`. No measured
residual widths, fitted meson masses, dispersive self-energies or width
override are included. Exact poles and full inclusive decay modes need
separate acceptance. Positivity and the matrix optical identity do not
by themselves establish a full higher-loop analytic QFT completion.
Overlapping or broad modes require the coupled inverse; `in_domain`
marks energy coverage and is not an isolated-resonance validity flag.

## Independent numerical checks

The focused tests pin a synthetic card with alpha=1/137.035999,
f=92.2, B0=134.9768²/6, m0=800, ma0=700, mchi=40, Lambda=1e6,
g_p=0.07, c_light=(0.7,-0.2,0.4),
g_light=(2e-6,-1e-6,3e-6), c_G=0.6, c_gamma=-1.3.
The matter masses are (2.16,4.67,95) MeV. An independent 70-digit
calculation differentiates the flavor-coordinate potential, diagonalizes
the canonical action, and applies separate rank-one photon/dark inverse
updates. At q=500 MeV it gives
`g_p h^T K^-1 e_a = 3.119144727069978188e-15 + 6.624625678367323286e-19 i`
MeV^-3 and `sigma v=3.024274745691347232e-21` MeV^-2.

Tests also pin all four generalized mode masses and photon widths,
and rates across independently located complex-pole windows. The
stored decimal inputs and values are in `test_coherent_flavor.py`.
Ordinary amplitude and rate pins allow 2e-10 relative arithmetic error.
Width pins allow 3e-10. The narrowest pole windows allow 5e-8 for
binary64 squared-mass subtraction. The bounds describe arithmetic error.
Additional checks cover Q_a and both representatives, induced R,
complex Hermitian cuts, the optical identity, mixed dark threshold
powers, the one-float-above-threshold opening, scalar/array parity,
additive-cut covariance, and the accepted projected interference zero.
The HLS-only engine extension additionally pins the real-vertex card at
q=1050 MeV to `sigma v=1.11841417426036552e-20` MeV^-2, with no
arbitrary residual width. The 600 and 1000 MeV results remain unchanged.
