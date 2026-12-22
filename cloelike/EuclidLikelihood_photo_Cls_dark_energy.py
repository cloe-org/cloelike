r"""Photometric angular power spectra with binned or splined dark energy.

The likelihoods are those of ``EuclidLikelihood_photo_Cls``. Only the
construction of the cosmology differs, see ``DarkEnergyMixin``.
"""

from typing import Optional

import numpy as np

from cloelib.cosmology.camb_cosmology import CAMBBackground
from cloelib.cosmology.HMcode2020Emu_cosmology import HMemuLinearPerturbations

from cloelike.dark_energy import (
    DEFAULT_N_EFF,
    SHARED_PARAMETERS,
    build_dark_energy_background,
    build_lcdm_background,
    check_dark_energy_options,
    get_dark_energy_model,
)
from cloelike.EuclidLikelihood_photo_Cls import (
    EuclidLikelihood_2x2pt,
    EuclidLikelihood_3x2pt,
    EuclidLikelihood_GCph,
    EuclidLikelihood_GGL,
    EuclidLikelihood_WL,
)


class DarkEnergyMixin:
    r"""Builds the cosmology of a binned or splined dark energy model.

    ``Background``, ``LinPerturbations`` and ``NonLinPerturbations`` are the three
    cloelib classes of one of these models:

    - ``DEBinnedEoS...``: needs ``zbin_edges``, samples ``w_i``
    - ``DEBinnedDensity...``: needs ``zbin_edges``, samples ``fde_i`` and
      optionally ``w0_transition``
    - ``DESplinedEoS...``: needs ``z_i``, samples ``w_i``
    - ``DESplinedDensity...``: needs ``z_i``, samples ``fde_i`` and optionally
      ``w0_transition``

    ``w_i``, ``fde_i`` and ``w0_transition`` are read from the ``parameters``
    dictionary, which does not need ``w0`` and ``wa``. ``w0_transition`` is
    ``w(z=0)`` of the cubic joining ``f_DE(0) = 1`` to the first bin centre or
    knot. If absent, cloelib uses -1 for the binned model and no such cubic
    (spline through all the knots) for the splined one.

    Parameters
    ----------
    args, kwargs:
        Arguments of the likelihood in ``EuclidLikelihood_photo_Cls``
    zbin_edges: np.ndarray
        Redshift bin edges of the binned models.
    z_i: np.ndarray
        Redshift knots of the splined models.
    w_transition: float
        Smoothing of the bin edges for ``DEBinnedEoSBackground``.
        ``None`` (default) uses 0.3, ``0`` keeps the bins sharp.
    fde_transition: float
        Smoothing of the bin edges for ``DEBinnedDensityBackground``.
        ``None`` (default) uses 0.3, ``0`` keeps the bins sharp.
    BackgroundLCDM: type
        Background class of the LCDM linear spectrum.
    LinPerturbationsLCDM: type
        Linear perturbations class of the LCDM linear spectrum.
    """

    def __init__(
        self,
        *args,
        zbin_edges: Optional[np.ndarray] = None,
        z_i: Optional[np.ndarray] = None,
        w_transition: Optional[float] = None,
        fde_transition: Optional[float] = None,
        BackgroundLCDM: type = CAMBBackground,
        LinPerturbationsLCDM: type = HMemuLinearPerturbations,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.BackgroundLCDM = BackgroundLCDM
        self.LinPerturbationsLCDM = LinPerturbationsLCDM
        self.dark_energy_options = check_dark_energy_options(
            self.Background,
            zbin_edges=zbin_edges,
            z_i=z_i,
            w_transition=w_transition,
            fde_transition=fde_transition,
        )
        prefix = get_dark_energy_model(self.Background)["prefix"]
        for perturbations in (self.LinPerturbations, self.NonLinPerturbations):
            if not perturbations.__name__.startswith(prefix):
                raise ValueError(
                    f"{perturbations.__name__} does not belong to the same dark "
                    f"energy model as {self.Background.__name__}."
                )
        if self.baryon_param_keys:
            raise ValueError(
                "settings['baryon_param_keys'] is not supported by the binned and "
                "splined dark energy models."
            )

    def _cosmo_key(self, parameters: dict) -> tuple:
        r"""Values of all the parameters that change the cosmology, used by the
        base class to decide whether the cached one can be reused."""
        values_name = get_dark_energy_model(self.Background)["values"]
        names = SHARED_PARAMETERS + ("gamma_MG", "alpha_s") + self.nonlinear_param_keys
        return (
            tuple(parameters[name] for name in names)
            + tuple(np.ravel(parameters[values_name]).tolist())
            + (
                parameters.get("w0_transition"),
                parameters.get("N_eff", DEFAULT_N_EFF),
            )
        )

    def _get_perturbations(self, parameters: dict) -> tuple:
        r"""Build (and cache) the background and the linear and nonlinear
        perturbations, as in the base class but for the dark energy model."""
        key = self._cosmo_key(parameters)
        cached = getattr(self, "_perturbations_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        background = build_dark_energy_background(
            self.Background, self.dark_energy_options, parameters
        )
        background_lcdm = build_lcdm_background(self.BackgroundLCDM, parameters)
        linear_lcdm = self.LinPerturbationsLCDM(background_lcdm, self.zs)
        linear = self.LinPerturbations(background, linear_lcdm)

        nonlinear_kwargs = dict(self.settings.get("nonlinear_kwargs", {}))
        nonlinear_kwargs.update({k: parameters[k] for k in self.nonlinear_param_keys})
        nonlinear = self.NonLinPerturbations(
            background, linear, self.zs, **nonlinear_kwargs
        )

        self.derived["sigma8_0"] = nonlinear.sigma8_0()
        result = (background, linear, nonlinear)
        self._perturbations_cache = (key, result)
        # Loop computers depend only on the cosmology; drop the old ones.
        self._loop_computers = {}
        return result


class EuclidLikelihood_WL_DE(DarkEnergyMixin, EuclidLikelihood_WL):
    """Weak lensing with binned or splined dark energy."""


class EuclidLikelihood_GCph_DE(DarkEnergyMixin, EuclidLikelihood_GCph):
    """Photometric clustering with binned or splined dark energy."""


class EuclidLikelihood_GGL_DE(DarkEnergyMixin, EuclidLikelihood_GGL):
    """Galaxy-galaxy lensing with binned or splined dark energy."""


class EuclidLikelihood_3x2pt_DE(DarkEnergyMixin, EuclidLikelihood_3x2pt):
    """3x2pt with binned or splined dark energy."""


class EuclidLikelihood_2x2pt_DE(DarkEnergyMixin, EuclidLikelihood_2x2pt):
    """2x2pt with binned or splined dark energy."""
