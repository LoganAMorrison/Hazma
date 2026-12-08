Neutral-pion Dalitz spectra
===========================

``hazma.spectra.dnde_positron_neutral_pion`` and
``hazma.spectra.dnde_photon_neutral_pion_dalitz`` return inclusive,
branch-weighted single-particle spectra per source pion, in MeV\ :sup:`-1`.
All energies are laboratory total energies in MeV. Each spectrum integrates
to :math:`B_D=0.01174`, the PDG 2025 central branching fraction for
:math:`\pi^0\to\gamma e^+e^-` [PDG]_. The uncertainty is 0.00035.
The measured branching fraction sets the normalization directly.

The positron and electron marginals are equal. A charge-summed spectrum is
twice the positron spectrum. Hazma CMB adapters that already multiply an
input positron spectrum by two require this single-charge provider directly.
The existing ``dnde_photon_neutral_pion`` box includes the two-photon
branching fraction. Sum it with the Dalitz photon spectrum to combine
the two branches. The existing axial-model yields use the two-photon
provider.

Distribution and approximation
------------------------------

Let :math:`M=m_{\pi^0}`, :math:`\rho=4m_e^2/M^2`,
:math:`x=m_{ee}^2/M^2`, :math:`\beta_e=\sqrt{1-\rho/x}`, and
:math:`c=\cos\theta`, where the positron angle is measured along the pair
flight direction in the pair rest frame. The leading-order Kroll--Wada
distribution is [NA62]_

.. math::

   \frac{d^2N}{dx\,dc} = \frac{3B_D}{8I}
   \frac{(1-x)^3}{x}\beta_e
   \left[1+c^2+\frac{\rho}{x}(1-c^2)\right](1+a_\pi x)^2,

   I = \int_\rho^1 dx\,\frac{(1-x)^3}{x}
       \sqrt{1-\rho/x}\left(1+\frac{\rho}{2x}\right)(1+a_\pi x)^2.

Here :math:`a_\pi=0.0315` is the MAMI measurement, with statistical and
systematic uncertainties 0.0026 and 0.0010 [MAMI]_. The measured form factor
is inserted into the leading-order density. Virtual radiative corrections,
additional real photons, and double-Dalitz decays are omitted. This is a
leading-order shape approximation, not an implementation of the radiative
corrections used when extracting the experimental slope.

The photon has :math:`E_\gamma^*=M(1-x)/2`; its marginal follows by a change
of variable. The positron has
:math:`E_+^*=M[1+x+(1-x)\beta_e c]/4`. For fixed positron energy,
:math:`t=4E_+^*/M`, the allowed pair interval solves

.. math::

   (4-2t+\rho)x^2+[t(t-2)-2\rho]x+\rho\leq0.

Changing from :math:`c` to :math:`E_+^*` cancels :math:`\beta_e` and gives

.. math::

   \frac{dN}{dE_+^*} = \frac{3B_D}{2MI}
   \int_{x_-}^{x_+}\frac{dx}{x}(1+a_\pi x)^2
   \left[(1-x)^2\left(1+\frac{\rho}{x}\right)+(t-1-x)^2\right].

The rest supports are :math:`m_e<E_+^*<M/2` and
:math:`0<E_\gamma^*<M(1-\rho)/2`. Values at the endpoints are zero.
The single-particle directions are isotropic because the parent has spin
zero, even though the pair-rest-frame angular density is not uniform.
The boost uses Hazma's convention

.. math::

   \frac{dN}{dE}=\frac{1}{2\gamma\beta}
   \int_{\gamma E-\gamma\beta p}^{\gamma E+\gamma\beta p}
   \frac{dE^*}{p^*}\frac{dN}{dE^*},

with the integration clipped to rest support. Massive daughters use
:math:`E^*=m_e\cosh y` to remove the inverse-momentum endpoint. Photons
use the pair-mass variable to resolve its threshold. The exact rest case
is evaluated directly; the near-rest intervals retain their widths without
subtracting nearly equal endpoints. Quadrature uses 24 nodes in the smooth
logarithmic pair interval and 256 nodes for normalization and boosts.

.. [PDG] S. Navas et al. (Particle Data Group), Phys. Rev. D 110, 030001
   (2024), 2025 update, `neutral-pion listing
   <https://pdg.lbl.gov/2025/listings/rpp2025-list-pi-zero.pdf>`_, p. 2.

.. [NA62] NA62 Collaboration, Phys. Lett. B 768 (2017) 38--45,
   `arXiv:1612.08162 <https://arxiv.org/abs/1612.08162>`_, introduction
   (double differential distribution in x and y, with y=beta_e c).

.. [MAMI] S. Prakhov et al., Phys. Rev. C 113, 065202 (2026),
   `arXiv:2512.03431v2 <https://arxiv.org/abs/2512.03431v2>`_.
