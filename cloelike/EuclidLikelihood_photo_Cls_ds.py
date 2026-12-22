r"""Photometric angular power spectra with dark scattering.

The likelihoods are those of ``EuclidLikelihood_photo_Cls``. Only the
construction of the cosmology differs, see ``DarkScatteringMixin``.
"""

from cloelib.cosmology.HMcode2020Emu_cosmology import (
    HMemuLinearPerturbations,
    HMemuNonLinearPerturbations,
)
from cloelib.cosmology.MGrowth_cosmology import MGrowthLinearPerturbations
from cloelib.cosmology.ReACTEmu_cosmology import (
    BoostedPerturbations,
    MGemuNonlinearBoost,
)

from cloelike.EuclidLikelihood_photo_Cls import (
    EuclidLikelihood_2x2pt,
    EuclidLikelihood_3x2pt,
    EuclidLikelihood_GCph,
    EuclidLikelihood_GGL,
    EuclidLikelihood_WL,
)

# Neutrino mass in eV of the LCDM spectrum to which the boost is applied. The
# boost emulator has no massive neutrinos; HMcode2020Emu needs a small mass.
MNU_LCDM = 0.0001


class DarkScatteringMixin:
    r"""Builds the cosmology of the dark scattering model.

    The background is w0wa. The linear spectrum is the w0wa one rescaled with the
    dark scattering growth of MGrowth. The nonlinear spectrum is the LCDM one
    without massive neutrinos multiplied by the MGEmu boost.

    The interaction strength ``xi`` is read from the ``parameters`` dictionary,
    in addition to the parameters of the likelihoods in
    ``EuclidLikelihood_photo_Cls``. ``settings["nonlinear_kwargs"]`` and
    ``settings["nonlinear_param_keys"]`` are passed to ``BaseNonLinPerturbations``.

    Parameters
    ----------
    args, kwargs:
        Arguments of the likelihood in ``EuclidLikelihood_photo_Cls``, with
        ``LinPerturbations=MGrowthLinearPerturbations`` and
        ``NonLinPerturbations=BoostedPerturbations``
    BaseLinPerturbations: type
        Linear perturbations class of the w0wa and LCDM spectra.
    BaseNonLinPerturbations: type
        Nonlinear perturbations class of the LCDM spectrum.
    """

    def __init__(
        self,
        *args,
        BaseLinPerturbations: type = HMemuLinearPerturbations,
        BaseNonLinPerturbations: type = HMemuNonLinearPerturbations,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.BaseLinPerturbations = BaseLinPerturbations
        self.BaseNonLinPerturbations = BaseNonLinPerturbations
        for name, expected in (
            ("LinPerturbations", MGrowthLinearPerturbations),
            ("NonLinPerturbations", BoostedPerturbations),
        ):
            if getattr(self, name) is not expected:
                raise ValueError(
                    f"Dark scattering needs {name}={expected.__name__}, "
                    f"got {getattr(self, name).__name__}."
                )
        if self.baryon_param_keys:
            raise ValueError(
                "settings['baryon_param_keys'] is not supported by dark scattering."
            )

    def _cosmo_key(self, parameters: dict) -> tuple:
        r"""Values of all the parameters that change the cosmology, used by the
        base class to decide whether the cached one can be reused."""
        return super()._cosmo_key(parameters) + (parameters["xi"],)

    def _get_perturbations(self, parameters: dict) -> tuple:
        r"""Build (and cache) the background and the linear and nonlinear
        perturbations, as in the base class but for dark scattering."""
        key = self._cosmo_key(parameters)
        cached = getattr(self, "_perturbations_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        model = {"gravity_model": "ds", "mgpars": {"xi": parameters["xi"]}}
        cosmology = {name: parameters[name] for name in self._BACKGROUND_PARAM_KEYS}
        background = self.Background(**cosmology)
        linear_w0wa = self.BaseLinPerturbations(background, self.zs)
        linear = self.LinPerturbations(background, linear_w0wa, **model)
        boost = MGemuNonlinearBoost(background, linear, self.zs, **model)

        background_lcdm = self.Background(
            **{**cosmology, "w0": -1.0, "wa": 0.0, "mnu": MNU_LCDM}
        )
        linear_lcdm = self.BaseLinPerturbations(background_lcdm, self.zs)
        nonlinear_kwargs = dict(self.settings.get("nonlinear_kwargs", {}))
        nonlinear_kwargs.update({k: parameters[k] for k in self.nonlinear_param_keys})
        nonlinear_lcdm = self.BaseNonLinPerturbations(
            background_lcdm, linear_lcdm, self.zs, **nonlinear_kwargs
        )
        nonlinear = self.NonLinPerturbations(
            linear, nonlinear_lcdm, boost.MGboost_interp
        )

        self.derived["sigma8_0"] = nonlinear.sigma8_0()
        result = (background, linear, nonlinear)
        self._perturbations_cache = (key, result)
        # Loop computers depend only on the cosmology; drop the old ones.
        self._loop_computers = {}
        return result


class EuclidLikelihood_WL_DS(DarkScatteringMixin, EuclidLikelihood_WL):
    """Weak lensing with dark scattering."""


class EuclidLikelihood_GCph_DS(DarkScatteringMixin, EuclidLikelihood_GCph):
    """Photometric clustering with dark scattering."""


class EuclidLikelihood_GGL_DS(DarkScatteringMixin, EuclidLikelihood_GGL):
    """Galaxy-galaxy lensing with dark scattering."""


class EuclidLikelihood_3x2pt_DS(DarkScatteringMixin, EuclidLikelihood_3x2pt):
    """3x2pt with dark scattering."""


class EuclidLikelihood_2x2pt_DS(DarkScatteringMixin, EuclidLikelihood_2x2pt):
    """2x2pt with dark scattering."""
