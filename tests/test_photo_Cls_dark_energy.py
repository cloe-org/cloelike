"""Binned and splined dark energy in the photometric Cls likelihoods.

The data are synthetic, so nothing is downloaded.
"""

import numpy as np
import pytest

pytest.importorskip("HMcode2020Emu")

from cloelib.cosmology import (  # noqa: E402
    binned_fdez_cosmology,
    binned_wz_cosmology,
    splined_fdez_cosmology,
    splined_wz_cosmology,
)
from cloelib.cosmology.camb_cosmology import CAMBBackground  # noqa: E402
from cloelib.cosmology.HMcode2020Emu_cosmology import (  # noqa: E402
    HMemuLinearPerturbations,
    HMemuNonLinearPerturbations,
)
from cloelike import EuclidLikelihood_photo_Cls_dark_energy as dark_energy  # noqa: E402
from cloelike.EuclidLikelihood_photo_Cls import (  # noqa: E402
    EuclidLikelihood_3x2pt,
    EuclidLikelihood_GCph,
)

EDGES = np.linspace(0.0, 3.0, 31)
CENTRES = 0.5 * (EDGES[1:] + EDGES[:-1])
KNOTS = np.linspace(0.0, 3.0, 12)
W0 = -0.9


def _fde(z):
    return (1.0 + z) ** (3.0 * (1.0 + W0))


# cloelib module, class prefix, fixed options, values for a constant w = W0
MODELS = {
    "binned_w": (
        binned_wz_cosmology,
        "DEBinnedEoS",
        {"zbin_edges": EDGES},
        {"w_i": np.full(30, W0)},
    ),
    "binned_fde": (
        binned_fdez_cosmology,
        "DEBinnedDensity",
        {"zbin_edges": EDGES, "fde_transition": 1.0},
        {"fde_i": _fde(CENTRES), "w0_transition": W0},
    ),
    "splined_w": (
        splined_wz_cosmology,
        "DESplinedEoS",
        {"z_i": KNOTS},
        {"w_i": np.full(12, W0)},
    ),
    "splined_fde": (
        splined_fdez_cosmology,
        "DESplinedDensity",
        {"z_i": KNOTS},
        {"fde_i": _fde(KNOTS)},
    ),
}

N_BINS = 2
PARAMETERS = {
    "H0": 67.0,
    "Omega_cdm0": 0.27,
    "Omega_b0": 0.049,
    "Omega_k0": 0.0,
    "ns": 0.96,
    "As": 2.1e-9,
    "mnu": 0.06,
    "N_mnu": 1,
    "alpha_s": 0.0,
    "gamma_MG": 0.545,
    "log10TAGN": 7.75,
    "AIA": 1.0,
    "EtaIA": 0.5,
    "CIA": 0.0134,
}
for i in range(1, N_BINS + 1):
    PARAMETERS |= {
        f"b1_photo_bin{i - 1}": 1.0 + 0.3 * i,
        f"magnification_bias_{i}": 0.2,
        f"dz_pos_{i}": 0.01,
        f"dz_shear_{i}": -0.01,
        f"width_pos_{i}": 1.0,
        f"width_shear_{i}": 1.0,
        f"multiplicative_bias_{i}": 0.01,
    }


def _data_and_settings():
    z = np.linspace(1.0e-3, 2.5, 100)
    dndz = np.array([np.exp(-0.5 * ((z - m) / 0.2) ** 2) for m in (0.6, 1.2)])
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    data = {
        "z_arr": z,
        "dndz_pos": dndz,
        "dndz_she": dndz,
        "ells": np.geomspace(20.0, 1500.0, 8),
    }
    return data, {"scale_cuts": {}, "galaxy_bias_model": "per_bin"}


def _likelihood(name, probe="3x2pt", **kwargs):
    module, prefix, options, _ = MODELS[name]
    data, settings = _data_and_settings()
    arguments = {
        "data": data,
        "settings": settings,
        "Background": getattr(module, prefix + "Background"),
        "LinPerturbations": getattr(module, prefix + "LinearPerturbations"),
        "NonLinPerturbations": getattr(module, prefix + "NonlinearPerturbations"),
        "mode": "uncoupled",
        **options,
        **kwargs,
    }
    return getattr(dark_energy, f"EuclidLikelihood_{probe}_DE")(**arguments)


def _parameters(name):
    return {**PARAMETERS, **MODELS[name][3]}


@pytest.fixture(scope="module")
def constant_w():
    """3x2pt from the standard likelihood, with w0 = W0."""
    data, settings = _data_and_settings()
    likelihood = EuclidLikelihood_3x2pt(
        data,
        settings,
        CAMBBackground,
        HMemuLinearPerturbations,
        HMemuNonLinearPerturbations,
        mode="uncoupled",
    )
    return likelihood.get_theory_vector_full({**PARAMETERS, "w0": W0, "wa": 0.0})


@pytest.mark.parametrize("name", MODELS)
def test_constant_w_matches_standard_likelihood(name, constant_w):
    vector = _likelihood(name).get_theory_vector_full(_parameters(name))
    # 3 WL, 4 GGL and 3 GCph pairs. The absolute tolerance is for the pair with
    # the lenses behind the sources, where the terms nearly cancel.
    pairs = vector.reshape(10, -1)
    expected = constant_w.reshape(10, -1)
    for probe in (slice(0, 3), slice(3, 7), slice(7, 10)):
        atol = 1e-4 * np.abs(expected[probe]).max()
        np.testing.assert_allclose(pairs[probe], expected[probe], rtol=1e-2, atol=atol)


@pytest.mark.parametrize("name", MODELS)
def test_probes_are_the_blocks_of_3x2pt(name):
    parameters = _parameters(name)
    full = _likelihood(name).get_theory_vector_full(parameters)
    blocks = [
        _likelihood(name, probe).get_theory_vector_full(parameters)
        for probe in ("WL", "GGL", "GCph")
    ]
    np.testing.assert_allclose(full, np.concatenate(blocks), rtol=1e-12)
    without_shear = _likelihood(name, "2x2pt").get_theory_vector_full(parameters)
    np.testing.assert_allclose(without_shear, np.concatenate(blocks[1:]), rtol=1e-12)


@pytest.mark.parametrize("name", MODELS)
def test_cosmology_is_built_once_and_only_when_it_changes(name):
    likelihood = _likelihood(name)
    n_builds = 0
    NonLinPerturbations = likelihood.NonLinPerturbations

    def counted(*args, **kwargs):
        nonlocal n_builds
        n_builds += 1
        return NonLinPerturbations(*args, **kwargs)

    likelihood.NonLinPerturbations = counted
    parameters = _parameters(name)
    first = likelihood.get_theory_vector_full(parameters)
    assert n_builds == 1

    # Nuisance parameters reuse the cosmology
    nuisance = {**parameters, "AIA": 2.0, "b1_photo_bin0": 1.5}
    assert not np.allclose(likelihood.get_theory_vector_full(nuisance), first)
    assert n_builds == 1

    # The dark energy values, also when modified in place, do not
    values = "w_i" if "w_i" in parameters else "fde_i"
    parameters[values] = parameters[values].copy()
    parameters[values][-2] *= 1.05
    likelihood.get_theory_vector_full(parameters)
    assert n_builds == 2
    parameters[values][-2] *= 1.05
    likelihood.get_theory_vector_full(parameters)
    assert n_builds == 3


@pytest.mark.parametrize("name", MODELS)
def test_rsd_matches_standard_likelihood(name):
    """Relative effect of RSD on the clustering of the first bin."""
    data, settings = _data_and_settings()
    data["ells"] = np.array([5.0, 10.0, 20.0, 100.0])
    standard = {**PARAMETERS, "w0": W0, "wa": 0.0}

    def rsd_effect(likelihood, parameters):
        vectors = []
        for include_rsd in (True, False):
            likelihood.settings["include_rsd"] = include_rsd
            likelihood._pos_tracer_cache = None
            vector = likelihood.get_theory_vector_full(parameters)
            vectors.append(vector.reshape(3, -1)[0])
        return vectors[0] / vectors[1]

    expected = rsd_effect(
        EuclidLikelihood_GCph(
            data,
            dict(settings),
            CAMBBackground,
            HMemuLinearPerturbations,
            HMemuNonLinearPerturbations,
            mode="uncoupled",
        ),
        standard,
    )
    likelihood = _likelihood(name, "GCph", data=data, settings=dict(settings))
    assert expected[0] > 1.05
    np.testing.assert_allclose(
        rsd_effect(likelihood, _parameters(name)), expected, rtol=2e-3
    )


@pytest.mark.parametrize("name", ["binned_fde", "splined_fde"])
def test_w0_transition_is_read_from_parameters(name):
    likelihood = _likelihood(name)
    vectors = []
    for w0 in (-1.0, -0.6):
        parameters = {**_parameters(name), "w0_transition": w0}
        vectors.append(likelihood.get_theory_vector_full(parameters))
        background, _, _ = likelihood._get_perturbations(parameters)
        assert background.w0_transition == w0
    assert not np.array_equal(*vectors)


@pytest.mark.parametrize(
    "name, option", [("binned_w", "w_transition"), ("binned_fde", "fde_transition")]
)
def test_bins_are_smoothed_by_default(name, option):
    for value, expected in ((None, 0.3), (0.0, 0.0)):
        likelihood = _likelihood(name, **{option: value})
        background, _, _ = likelihood._get_perturbations(_parameters(name))
        assert getattr(background, option) == expected


@pytest.mark.parametrize(
    "name, kwargs, message",
    [
        ("binned_w", {"zbin_edges": None}, "requires zbin_edges"),
        ("splined_fde", {"z_i": None}, "requires z_i"),
        ("splined_w", {"w_transition": 0.3}, "does not use"),
        ("binned_w", {"Background": CAMBBackground}, "not a supported"),
        (
            "binned_w",
            {"LinPerturbations": HMemuLinearPerturbations},
            "does not belong to the same",
        ),
    ],
)
def test_inconsistent_options_raise(name, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _likelihood(name, **kwargs)
