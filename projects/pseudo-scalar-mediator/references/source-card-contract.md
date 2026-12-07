# Generic pseudoscalar source cards

`hazma.pseudo_scalar_mediator._source.PseudoScalarSource` is a private,
immutable input record. It does not expose a public numerical model.
The module docstring defines every operator factor, sign, dual tensor and
mass unit. Non-derivative flavor couplings agree with the existing private
`_rates` convention; derivative and gauge coefficients are explicit input
conventions requiring independent reference matching before a numerical
provider can consume them.

All nine charged fermion flavors are stored in copied, read-only maps.
Missing flavors mean zero; unknown flavors, booleans, complex values and
nonfinite inputs fail validation. Masses and Lambda use MeV and must be
positive. An optional width override uses MeV and must be nonnegative.
Couplings are dimensionless finite real numbers. Lambda is an operator
suppression scale, not a QCD running scale. No running-mass or
renormalization scheme is inferred.

`qa="minv"` is an unevaluated inverse-light-quark-mass prescription;
an explicit trace-one `(u,d,s)` tuple is stored as requested. Neither
representative selector transforms the input. `theory="chpt"` or `"hls"`
requests a provider and does not establish its availability, domain or
precision. The width override records a requested propagator width;
`None` requests a computed width. Explicit zero is an isolated diagnostic
request, distinct from `None` in JSON and fingerprint, and requires a
downstream guard against a singular isolated response. It does not assert
a physical zero total width or authorize arbitrary coherent-cut overrides.
An override does not change physical partial widths, branching fractions
or a shared cut matrix. A consumer must separately specify and validate
those choices.

`to_json()` emits canonical sorted compact JSON with schema version,
normalization identifier, units and all parameters. `from_json()` validates
those structural fields and rejects missing, unknown and duplicate fields.
SHA-256 of the UTF-8 JSON is the fingerprint. Integer/float inputs, map
insertion order, omitted zero flavor entries and signed zero canonicalize
to the same request. Different Q_a prescriptions, representatives, theories
and width overrides remain distinct requests. This is a request fingerprint,
not a claim of field-redefinition invariance or physical equivalence.

The named Yukawa, gluonic, isovector, electron-only and mixed-CP constructors
set specified input coefficients. Yukawa means `g_f = strength*m_f/vh` with
the shared `hazma.parameters` values; it does not supply a QCD mass scheme.
The five `benchmarks/source-*.json` files use synthetic illustrative inputs,
not fitted or independently accepted physics benchmarks. Regenerate them
with `python projects/pseudo-scalar-mediator/references/emit_source_cards.py`.
They carry no assertion that hadronic, gluonic, derivative or mixed-CP
predictions are available. Their role is reproducible card construction.
