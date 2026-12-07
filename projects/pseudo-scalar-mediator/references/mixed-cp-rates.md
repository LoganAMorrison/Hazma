# Mixed scalar and pseudoscalar Dirac rates

Use `L_int = -a chibar (g_s + i g_p gamma5) chi`, metric (+---), real
dimensionless couplings, and `ubar u=2m`, `vbar v=-2m`. Energies and masses
are in MeV; widths are in MeV and rates in MeV^-2. The spin-summed decay
density is `2s(g_p^2 + g_s^2 beta_chi^2)`. Two-body phase space gives
`Gamma_chichi(q)=q beta_chi(g_p^2+g_s^2 beta_chi^2)/(8 pi)`.
The reversed incoming density averages four spins, giving
`s(g_p^2+g_s^2 beta_chi^2)/2`.

For the exclusive identical-aa channel define `E=q/2`, incoming momentum
`p`, outgoing momentum `k`, `z=cos(theta)`, `A=s/2-ma^2`, `B=2pk`,
`D_t=-A+Bz`, `D_u=-A-Bz`, and `H=A^2-B^2 z^2`.
Both exchange diagrams add. With `G=g_s+i g_p gamma5`, their operator is
`G (slash(p1-k1)+m) G/D_t + G (slash(p1-k2)+m) G/D_u`.
The Dirac equations reduce its external matrix element to

```text
M = vbar [C_S + i C_P gamma5 + C_V slash(k1)] u
C_S = -4m g_s^2 A/H
C_P = -4m g_s g_p A/H
C_V =  2(g_s^2+g_p^2) B z/H.
```

The scalar/vector spin traces are `2p^2`, `2E^2 k^2(1-beta_chi^2 z^2)`
and cross trace `2mpkz`. The pseudoscalar trace is `2E^2`, with zero
interference with the other two after spin averaging. Thus

```text
<|M|^2> = 2(C_S p + C_V m k z)^2
          + 2 C_V^2 E^2 k^2 (1-z^2) + 2 C_P^2 E^2.
sigma v_Moller = beta_a/(32 pi s) integral[-1,1] <|M|^2> dz.
```

The rate includes the identical-particle factor 1/2!, the initial spin
average 1/4, and `v_Moller=2 beta_chi`; no population factor is included.
Positive spin squares avoid the cancellations in separately squared
exchange diagrams. The implementation integrates with relative tolerance
2e-11 after `z=tanh(Lu)/sqrt(x)`, `x=B^2/A^2`,
`L=atanh(sqrt(x))`, on `u in [0,1]`, doubling for evenness. The small
complement is formed as
`1-x=[(2ma/q)^4+4 beta_a^2 (2m/q)^2]/(1+beta_a^2)^2`.
This resolves forward enhancement without losing the fermion mass.
Kinematics with a float64-unresolved angular endpoint are rejected.

At incoming rest with `y=ma^2/m^2<1`, the mixed rate is
`g_s^2 g_p^2 sqrt(1-y)/(2 pi m^2 (2-y)^2)`.
Each pure coupling is p wave. Put `f=1-y`, `d=1+f`; the coefficient of
`v_Moller^2` is

```text
b_S = g_s^4 sqrt(f) [d^2 - 2df/3 + f^2/3]/(8 pi m^2 d^4)
b_P = g_p^4 f^(5/2)/(24 pi m^2 d^4).
```

At the outgoing threshold with `ma>m`, scalar and mixed rates turn on
as `beta_a`, while pure P turns on as `beta_a^5`. For equal masses the
corresponding powers are `beta^3`, `beta`, and `beta^7`. Exact outgoing
closure always gives zero. A nonzero mixed rate at incoming rest gives
an infinite cross section; dividing a zero rate by zero flux returns zero.

`test_mixed_cp.py` checks explicit external spinors, elementary gamma
traces, threshold neighbors, broadcasting, coupling signs and invalid
inputs. Its 13 numerical pins are reproduced by
`projects/pseudo-scalar-mediator/references/check_mixed_cp_spinors.py`,
run from the repository root with the editable Python environment.
That script uses 60-digit external
spinors and direct angular integration of the uncontracted t/u matrices,
at exact binary64 inputs; it does not use the reduced spin-square formula.
The pins include the first representable open energies in all three
threshold regimes and `q/m=10^6`. Measured maximum relative residual is
4.5e-16; the regression budget is 5e-13.

A separate 303-point comparison with the pure-P closed-form kernel,
covering threshold neighbors through 100 times threshold, agrees within
1.7e-12. A 1000-point mixed scan from 294.00001 to 10^6 MeV with
`m=147`, `ma=112`, `(g_s,g_p)=(0.3,0.4)` takes about 56 microseconds per
point on the development machine. Quadrature is evaluated independently
at each broadcast point. These are exclusive tree-level rates: no cubic
vertex, off-shell final mediator treatment, or higher multiplicity is
included. Factorized mediator decay yields require a separate narrow-width
and channel-completeness check.
