"""Binned and splined dark energy in the GCspectro multipole likelihood.

The data are synthetic, so nothing is downloaded.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pbjcosmo")

from cloelib.cosmology.binned_fdez_cosmology import DEBinnedDensityBackground  # noqa: E402
from cloelib.cosmology.binned_wz_cosmology import DEBinnedEoSBackground  # noqa: E402
from cloelib.cosmology.camb_cosmology import CAMBBackground  # noqa: E402
from cloelib.cosmology.HMcode2020Emu_cosmology import (  # noqa: E402
    HMemuLinearPerturbations,
)
from cloelib.cosmology.splined_fdez_cosmology import DESplinedDensityBackground  # noqa: E402
from cloelib.cosmology.splined_wz_cosmology import DESplinedEoSBackground  # noqa: E402
from cloelib.observables.spectro.PBJ_spectro import PBJSpectroPower  # noqa: E402
from cloelib.observables.spectro.PBJ_spectro_darkenergy import (  # noqa: E402
    PBJSpectroPowerDarkEnergy,
)
from cloelike.EuclidLikelihood_GCspectro_Pls import (  # noqa: E402
    EuclidLikelihood_GCspectro_Pls,
)

pytestmark = pytest.mark.filterwarnings("ignore:No mixing matrix")

REDSHIFTS = ["1.0", "1.4"]
EDGES = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
KNOTS = np.array([0.0, 0.5, 1.0, 2.0, 3.0])

# Background class, constructor options, LCDM values, non-LCDM values
MODELS = {
    "binned_w": (
        DEBinnedEoSBackground,
        {"zbin_edges": EDGES},
        {"w_i": -np.ones(4)},
        {"w_i": np.array([-0.8, -0.9, -1.0, -1.0])},
    ),
    "binned_fde": (
        DEBinnedDensityBackground,
        {"zbin_edges": EDGES},
        {"fde_i": np.ones(4)},
        {"fde_i": np.array([1.1, 1.2, 1.2, 1.2])},
    ),
    "splined_w": (
        DESplinedEoSBackground,
        {"z_i": KNOTS},
        {"w_i": -np.ones(5)},
        {"w_i": np.array([-0.8, -0.85, -0.9, -1.0, -1.0])},
    ),
    "splined_fde": (
        DESplinedDensityBackground,
        {"z_i": KNOTS},
        {"fde_i": np.ones(5)},
        {"fde_i": np.array([1.0, 1.1, 1.2, 1.2, 1.2])},
    ),
}

FIDUCIAL = dict(H0=67.0, Omega_b0=0.049, mnu=0.06, As=2.1e-9, ns=0.96, w0=-1.0, wa=0.0)
PARAMETERS = {
    **FIDUCIAL,
    "Omega_cdm0": 0.27,
    "Omega_k0": 0.0,
    "alpha_s": 0.0,
    "gamma_MG": 0.545,
    "N_mnu": 1,
    **{
        name: np.array(values)
        for name, values in {
            "b1": [1.4, 2.0],
            "b2": [0.7, 1.2],
            "bG2": [-0.16, -0.40],
            "bG3": [0.3, 0.8],
            "c0": [10.0, 10.0],
            "c2": [10.0, 10.0],
            "c4": [5.0, 5.0],
            "ck4": [0.0, 0.0],
            "aP": [0.0, 0.0],
            "Psn": [0.0, 0.0],
            "e0k2": [0.0, 0.0],
            "e2k2": [0.0, 0.0],
            "NP0": [1.0, 1.0],
            "NP20": [0.0, 0.0],
            "NP22": [0.0, 0.0],
            "fcorr": [1.0, 1.0],
            "sigmaz": [0.0, 0.0],
        }.items()
    },
}
AM_PRIORS = {z: {"c0": [0.0, 100.0], "c2": [0.0, 100.0]} for z in REDSHIFTS}
TCM_PARAMS = {"b1": (0.5, 1), "c0": (1, 2)}


def _data():
    k = np.linspace(0.02, 0.18, 9)  # h/Mpc
    amplitude = {0: 2.0e4, 2: 1.0e4, 4: 1.0e3}
    multipoles = {ell: amp * (k / 0.05) ** -1.2 for ell, amp in amplitude.items()}
    zeros = np.zeros((k.size, k.size))
    covariance = {
        f"{a}-{b}": np.diag((0.1 * multipoles[a]) ** 2) if a == b else zeros
        for a in multipoles
        for b in multipoles
    }
    fiducial = {**FIDUCIAL, "Omega_m0": 0.319, "Omega_cdm0": 0.27, "Omega_k0": 0.0}
    fiducial.update(N_mnu=1, N_eff=3.044, alpha_s=0.0)
    entry = {
        "datavec": SimpleNamespace(
            keff=k, nbar=1e-3, multipoles=multipoles, fiducial_cosmology=fiducial
        ),
        "covariance": SimpleNamespace(covariance=covariance),
    }
    return {"GCspectro": {z: entry for z in REDSHIFTS}}


def _likelihood(name=None, **kwargs):
    cuts = {ell: [0.0, 0.1] for ell in ("ell0", "ell2", "ell4")}
    options = {"Background": CAMBBackground, "SpectroPower": PBJSpectroPower}
    if name is not None:
        background, nodes, _, _ = MODELS[name]
        options = {
            "Background": background,
            "SpectroPower": PBJSpectroPowerDarkEnergy,
            "BackgroundLCDM": CAMBBackground,
            **nodes,
        }
    return EuclidLikelihood_GCspectro_Pls(
        data=_data(),
        settings={"GCspectro": {"scale_cuts": {z: cuts for z in REDSHIFTS}}},
        **{"Perturbations": HMemuLinearPerturbations, **options, **kwargs},
    )


def _multipoles(like, parameters):
    theory = like.get_theory_vector(parameters)
    theory = theory[0] if isinstance(theory, tuple) else theory
    return np.concatenate([np.ravel(vector) for vector in theory])


@pytest.mark.parametrize("name", MODELS)
def test_lcdm_limit_matches_standard_pbj(name):
    # Growth from MGrowth and from the emulator differ by about 0.2%
    expected = _multipoles(_likelihood(), PARAMETERS)
    value = _multipoles(_likelihood(name), {**PARAMETERS, **MODELS[name][2]})
    np.testing.assert_allclose(value, expected, rtol=1e-2)


def test_splined_and_wcdm_distances_agree():
    """Constant w=-0.9 in the spline against CAMB, at the AP redshifts."""
    parameters = {**PARAMETERS, "w_i": np.full(5, -0.9)}
    _, linear = _likelihood("splined_w")._dark_energy_perturbations(parameters)
    names = ("H0", "Omega_cdm0", "Omega_b0", "Omega_k0", "ns", "As", "mnu", "N_mnu")
    wcdm = CAMBBackground(
        **{key: PARAMETERS[key] for key in names}, w0=-0.9, wa=0.0, gamma_MG=0.545
    )
    for method in ("hubble_parameter", "angular_diameter_distance"):
        for z in (1.0, 1.4):
            np.testing.assert_allclose(
                getattr(linear.background, method)(z),
                getattr(wcdm, method)(z),
                rtol=1e-3,
            )


@pytest.mark.parametrize("name", MODELS)
def test_dark_energy_changes_loglike(name):
    like = _likelihood(name)
    lcdm = like.loglike({**PARAMETERS, **MODELS[name][2]})
    dark_energy = like.loglike({**PARAMETERS, **MODELS[name][3]})
    assert np.isfinite(dark_energy)
    assert abs(dark_energy - lcdm) > 1e-2


@pytest.mark.parametrize("name", MODELS)
def test_marginalisation_with_tcm(name):
    like = _likelihood(name, AM_priors=AM_PRIORS, TCM_params=TCM_PARAMS)
    assert np.isfinite(like.loglike_AM({**PARAMETERS, **MODELS[name][3]}))


@pytest.mark.parametrize("name", MODELS)
def test_fiducial_background_is_w0wa(name):
    assert isinstance(_likelihood(name).background_fiducial, CAMBBackground)


@pytest.mark.parametrize("name", ["binned_fde", "splined_fde"])
def test_w0_transition_is_read_from_parameters(name):
    like = _likelihood(name)
    parameters = {**PARAMETERS, **MODELS[name][3]}
    loglikes = []
    for w0 in (-1.0, -0.6):
        sampled = {**parameters, "w0_transition": w0}
        _, linear = like._dark_energy_perturbations(sampled)
        assert linear.background.w0_transition == w0
        assert linear.w0_transition == w0
        loglikes.append(like.loglike(sampled))
    assert loglikes[0] != loglikes[1]


@pytest.mark.parametrize("name, default", [("binned_fde", -1.0), ("splined_fde", None)])
def test_w0_transition_default_is_the_cloelib_one(name, default):
    _, linear = _likelihood(name)._dark_energy_perturbations(
        {**PARAMETERS, **MODELS[name][3]}
    )
    assert linear.background.w0_transition == default


def test_bias_relation_is_the_shared_one():
    parameters = {**PARAMETERS, **MODELS["binned_w"][3]}
    explicit = dict(parameters)
    explicit["bG3"] = -(parameters["b1"] - 1.0) / 6.0 - 2.5 * parameters["bG2"]
    related = _likelihood("binned_w", bias_relations=["bGam3_coevolution"])
    assert related.loglike(parameters) == pytest.approx(
        _likelihood("binned_w").loglike(explicit), rel=1e-12
    )


@pytest.mark.parametrize(
    "name, kwargs, message",
    [
        ("binned_w", {"zbin_edges": None}, "requires zbin_edges"),
        ("splined_w", {"z_i": None}, "requires z_i"),
        ("splined_w", {"zbin_edges": EDGES}, "does not use"),
        ("binned_w", {"fde_transition": 0.2}, "does not use"),
        ("binned_w", {"BackgroundLCDM": None}, "BackgroundLCDM"),
        ("binned_w", {"SpectroPower": PBJSpectroPower}, "PBJSpectroPowerDarkEnergy"),
        ("binned_w", {"Background": CAMBBackground}, "not a supported"),
        (None, {"zbin_edges": EDGES}, "PBJSpectroPowerDarkEnergy"),
    ],
)
def test_inconsistent_options_raise(name, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _likelihood(name, **kwargs)


@pytest.mark.parametrize(
    "name, option", [("binned_w", "w_transition"), ("binned_fde", "fde_transition")]
)
def test_bins_are_smoothed_by_default(name, option):
    parameters = {**PARAMETERS, **MODELS[name][3]}

    def background(**kwargs):
        like = _likelihood(name, **kwargs)
        return like._dark_energy_perturbations(parameters)[1].background

    assert getattr(background(), option) == 0.3
    assert getattr(background(**{option: 0.0}), option) == 0.0


def test_wrong_number_of_values_raises():
    with pytest.raises(ValueError, match="w_i has shape"):
        _likelihood("binned_w").loglike({**PARAMETERS, "w_i": -np.ones(5)})
