# Elementary pseudoscalar matching

This private provider consumes the immutable source card without changing
its fields, mass inputs, serialization or request fingerprint. All masses
and virtual energies below are in MeV. It supplies elementary coefficients
and light-flavor spurions; it does not supply a meson propagator, physical
meson masses, a hadronic decay amplitude or an inclusive prediction.

## Conventions and axial identity

Write the card interactions as

\[
 -ia\sum_f g_f\bar f\gamma_5 f
 +\frac{\partial_\mu a}{2\Lambda}\sum_f c_f\bar f\gamma^\mu\gamma_5 f
 +\frac{\alpha_s c_G}{8\pi\Lambda}aG\widetilde G
 +\frac{\alpha c_\gamma}{8\pi\Lambda}aF\widetilde F.
\]

Use the metric and dual tensor specified by `_source.py`. The anomalous
current identity fixes the mass-basis coefficients to

\[
 g_f^{\rm eff}=g_f+\frac{m_fc_f}{\Lambda},\qquad
 c_G^{\rm mass}=c_G+\sum_q c_q,\qquad
 c_\gamma^{\rm mass}=c_\gamma+2\sum_f N_c^f Q_f^2 c_f.
\]

In particular, the photon shift has a **positive** sign. A rate or a pole
residue alone cannot fix this signed regular term. These equations follow
by integrating the derivative current by parts using the anomaly;
[Bauer, Neubert and Thamm, Eq. (15)](https://arxiv.org/abs/1708.00443)
gives the identity in this normalization. Couplings here are specified at
the matching input point, with no evolution from Lambda or electroweak
matching. The general running and threshold framework is described in
[Bauer et al., Sections 2, 5 and 7](https://arxiv.org/abs/2012.12272).

## Finite triangles and heavy thresholds

Define tau=4m^2/q^2 and

\[
 F_m(\tau)=-\tau f(\tau)^2,\qquad F_d=1+F_m,
\quad
 f(\tau)=\begin{cases}
 \arcsin(1/\sqrt\tau),&\tau\ge1,\\
 \pi/2+i\operatorname{arcosh}(1/\sqrt\tau),&0<\tau<1.
 \end{cases}
\]

The imaginary part of F_m is negative on the physical q^2+i0 sheet.
At q=0, F_m=-1 and F_d=0; at q=2m, F_m=-pi^2/4. With
x=q/(2m), the stable expansion is

```text
F_d=-x²/3-8x⁴/45-4x⁶/35-128x⁸/1575-128x¹⁰/2079-1024x¹²/21021+O(x¹⁴).
```

The coefficient of x^(2n-2) in arcsin(x)²/x² is
`4^n/(2*n²*binomial(2n,n))`. Evaluating through x^12 for x<=0.05
avoids subtracting two unit-sized numbers; its omitted tail is below
4e-17 relative to the leading derivative term. For each perturbative
charged flavor define

\[
 T_f(q)=c_f F_d+\frac{\Lambda g_f}{m_f}F_m.
\]

The equivalent form is c_f+(Lambda*g_eff/m_f)*F_m. Thus the anomaly
and triangle must occur once each. `fermion_loop` evaluates either form
factor for positive masses and nonnegative energies, including complex
threshold continuation. The finite heavy-gluon coefficient is

\[
 C_G(q)=c_G+\sum_{Q=c,b,t}T_Q(q).
\]

The matched three-light-flavor provider requires q<2m_Q for every heavy
flavor with nonzero g_Q or c_Q. This keeps C_G real; crossing an active
heavy threshold requires a different channel/cut provider and is rejected.
A source with no heavy couplings has no heavy-threshold ceiling. Retaining
the triangle is one-loop finite-mass matching, not an all-order QCD
calculation or a claim of accuracy near quarkonium. In the local limit,
C_G(0)=c_G-sum_Q Lambda*g_Q/m_Q; derivative heavy couplings decouple.
The shared Hazma masses are used throughout. No running-mass scheme,
bound-state effects or QCD corrections are supplied.

## Light spurions and invariants

After a trace-one Q_a rotation removes C_G, write the light interactions
as -ia*P_q*qbar*gamma5*q + da*A_q*qbar*gamma*gamma5*q, and the photon
contact as +alpha*K*a*F*Ftilde/(8*pi). In u,d,s order,

\[
 A_q=\frac{c_q+C_G Q_{a,q}}{2\Lambda},\qquad
 P_q=g_q-\frac{m_q C_G Q_{a,q}}{\Lambda},\qquad
 K=\frac{c_\gamma-6 C_G\sum_q Q_{a,q}Q_q^2}{\Lambda}.
\]

P is dimensionless; A and K have units MeV^-1. K excludes the charged
heavy-fermion and lepton photon triangles. The inverse-mass prescription
uses w_q=(1/m_q)/sum_r(1/m_r). Explicit Q_a entries retain the card's
trace-one tolerance of 1e-12; finite precision can leave residual
invariance errors proportional to that tolerance.

Changing Q_a, or a traceless meson-field convention, acts as
A -> A+d, P -> P-2m*d, K -> K-12 sum_q d_q Q_q^2, with sum d=0.
Consequently the five invariant components are

\[
 I_q=P_q+2m_q A_q=g_q+m_qc_q/\Lambda,\qquad
 S=\sum_q A_q=(\sum_q c_q+C_G)/(2\Lambda),
\]
\[
 J=K+12\sum_q A_qQ_q^2
   =(c_\gamma+6\sum_q c_qQ_q^2)/\Lambda.
\]

S is the axial trace and sum I the density-invariant trace; sum P itself
depends on the representative. For T0=identity/sqrt(6), Tr(A*T0)=S/sqrt(6).
These follow the invariant construction of
[Balkin et al., Eqs. (1)–(6), JHEP 03 (2026) 086](https://arxiv.org/abs/2506.15637).
To translate that paper at the input level, use f_a=Lambda,
beta_q=Lambda*g_q/(2m_q), c_q(paper)=c_q(card)/2,
c_g(paper)=-c_G(card), and c_gamma(paper)=-c_gamma(card)/2.
After finite heavy matching, substitute C_G for c_G in these light-sector
identities. They describe source algebra; no U(3) propagator is inferred.

Both canonical representatives are derived by solving these equations:

- **no-mass-mixing:** set every P_q=p0, where
  p0=[sum_q I_q/m_q-2S]/sum_q(1/m_q), then A_q=(I_q-p0)/(2m_q).
  This removes the traceless mass spurion, not the U(3) singlet density.
- **inverse-mass-singlet:** set A_q=S*w_q, then P_q=I_q-2m_q*A_q.

In either case K=J-12 sum A_q Q_q^2. The invariants agree between
representatives, although the regular photon contact need not. Physical
meson-mass substitutions or a resummed propagator cannot establish their
equivalence without the corresponding meson amplitudes and field changes.

## Regular photon coefficient and checks

The implemented regular coefficient in +h*a*F*Ftilde/4 is

\[
 h_{\rm reg}(q)=\frac{\alpha}{2\pi}
 \left[K+\frac{2}{\Lambda}
 \sum_{f=c,b,t,e,\mu,\tau}N_c^f Q_f^2 T_f(q)\right].
\]

The selected representative fixes K. Meson exchange must use that same
representative. Light quarks are not also included as perturbative photon
triangles, which would double count the chiral sector. For a purely
leptonic source this is the complete one-loop photon coefficient. A pure
derivative electron source vanishes at q=0; an equal nonderivative source
does not unless the positive anomaly contact accompanies it.

`test_matching.py` reads frozen 80-digit analytic loop references generated
at 100-digit working precision. Reproduce the data from the repository root:

```sh
python projects/pseudo-scalar-mediator/references/check_matching_loops.py \
  > test/pseudo_scalar_mediator/matching_loop_pins.json
```

The generator uses mpmath from the development group; pytest reads only
the stored decimals and requires no optional high-precision dependency.
Checks cover zero/threshold/asymptotic limits, the signed electron contact,
heavy decoupling and active-threshold rejection, all-flavor mass-basis
conversion, Q_a transformations and both representatives. Algebraic checks
use 2e-16 to 5e-14 relative tolerances for ordinary floating-point rounding;
near-threshold loop checks use up to 3e-12 because square-root sensitivity
amplifies roundoff. Small absolute tolerances apply only at algebraic zeros.
Card bytes and fingerprints are checked unchanged. These checks establish
source matching, not complete hadronic observables.
