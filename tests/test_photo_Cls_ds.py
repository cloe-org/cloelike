"""Dark scattering in the photometric Cls likelihoods.

The data are synthetic, so nothing is downloaded.
"""

import numpy as np
import pytest

pytest.importorskip("HMcode2020Emu")
pytest.importorskip("MGrowth")
pytest.importorskip("MGEmu")

from cloelib.cosmology.camb_cosmology import CAMBBackground  # noqa: E402
from cloelib.cosmology.HMcode2020Emu_cosmology import (  # noqa: E402
    HMemuLinearPerturbations,
    HMemuNonLinearPerturbations,
)
from cloelib.cosmology.MGrowth_cosmology import MGrowthLinearPerturbations  # noqa: E402
from cloelib.cosmology.ReACTEmu_cosmology import BoostedPerturbations  # noqa: E402
from cloelike import EuclidLikelihood_photo_Cls_ds as dark_scattering  # noqa: E402
from cloelike.EuclidLikelihood_photo_Cls import EuclidLikelihood_3x2pt  # noqa: E402

N_BINS = 2
PARAMETERS = {
    "H0": 67.0,
    "Omega_cdm0": 0.27,
    "Omega_b0": 0.049,
    "Omega_k0": 0.0,
    "w0": -0.9,
    "wa": -0.2,
    "xi": 50.0,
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


def _likelihood(probe="3x2pt", **kwargs):
    data, settings = _data_and_settings()
    arguments = {
        "data": data,
        "settings": settings,
        "Background": CAMBBackground,
        "LinPerturbations": MGrowthLinearPerturbations,
        "NonLinPerturbations": BoostedPerturbations,
        "mode": "uncoupled",
        **kwargs,
    }
    return getattr(dark_scattering, f"EuclidLikelihood_{probe}_DS")(**arguments)


def test_no_interaction_matches_lcdm():
    """Without interaction, w = -1 and massless neutrinos is LCDM."""
    parameters = {**PARAMETERS, "xi": 0.0, "w0": -1.0, "wa": 0.0, "mnu": 0.0001}
    data, settings = _data_and_settings()
    lcdm = EuclidLikelihood_3x2pt(
        data,
        settings,
        CAMBBackground,
        HMemuLinearPerturbations,
        HMemuNonLinearPerturbations,
        mode="uncoupled",
    )
    # 3 WL, 4 GGL and 3 GCph pairs. The absolute tolerance is for the pair with
    # the lenses behind the sources, where the terms nearly cancel.
    pairs = _likelihood().get_theory_vector_full(parameters).reshape(10, -1)
    expected = lcdm.get_theory_vector_full(parameters).reshape(10, -1)
    for probe in (slice(0, 3), slice(3, 7), slice(7, 10)):
        atol = 1e-4 * np.abs(expected[probe]).max()
        np.testing.assert_allclose(pairs[probe], expected[probe], rtol=1e-2, atol=atol)


@pytest.mark.parametrize("w0, sign", [(-0.9, -1), (-1.1, 1)])
def test_interaction_changes_structure_with_the_sign_of_1_plus_w(w0, sign):
    """The scattering term is proportional to xi * (1 + w): friction for
    w > -1, enhanced growth for w < -1."""
    likelihood = _likelihood("WL")
    parameters = {**PARAMETERS, "w0": w0, "wa": 0.0}
    without = likelihood.get_theory_vector_full({**parameters, "xi": 0.0})
    sigma8_without = likelihood.derived["sigma8_0"]
    with_interaction = likelihood.get_theory_vector_full({**parameters, "xi": 50.0})
    assert np.all(sign * (with_interaction - without) > 0)
    assert np.all(sign * (likelihood.derived["sigma8_0"] - sigma8_without) > 0)


def test_rsd_adds_large_scale_clustering():
    """RSD boosts the clustering on large scales only, and friction reduces it."""
    data, settings = _data_and_settings()
    data["ells"] = np.array([10.0, 1000.0])
    parameters = {**PARAMETERS, "wa": 0.0}

    def rsd_effect(xi):
        vectors = [
            _likelihood(
                "GCph", data=data, settings={**settings, "include_rsd": include_rsd}
            ).get_theory_vector_full({**parameters, "xi": xi})
            for include_rsd in (True, False)
        ]
        return vectors[0][:2] / vectors[1][:2]

    without = rsd_effect(0.0)
    assert without[0] > 1.02
    np.testing.assert_allclose(without[1], 1.0, atol=1e-3)
    assert 1.0 < rsd_effect(50.0)[0] < without[0]


def test_probes_are_the_blocks_of_3x2pt():
    full = _likelihood().get_theory_vector_full(PARAMETERS)
    blocks = [
        _likelihood(probe).get_theory_vector_full(PARAMETERS)
        for probe in ("WL", "GGL", "GCph")
    ]
    np.testing.assert_allclose(full, np.concatenate(blocks), rtol=1e-12)
    without_shear = _likelihood("2x2pt").get_theory_vector_full(PARAMETERS)
    np.testing.assert_allclose(without_shear, np.concatenate(blocks[1:]), rtol=1e-12)


def test_cosmology_is_built_once_and_only_when_it_changes(monkeypatch):
    n_builds = 0
    MGemuNonlinearBoost = dark_scattering.MGemuNonlinearBoost

    def counted(*args, **kwargs):
        nonlocal n_builds
        n_builds += 1
        return MGemuNonlinearBoost(*args, **kwargs)

    monkeypatch.setattr(dark_scattering, "MGemuNonlinearBoost", counted)
    likelihood = _likelihood()
    first = likelihood.get_theory_vector_full(PARAMETERS)
    assert n_builds == 1

    # Nuisance parameters reuse the cosmology
    nuisance = {**PARAMETERS, "AIA": 2.0, "b1_photo_bin0": 1.5}
    assert not np.allclose(likelihood.get_theory_vector_full(nuisance), first)
    assert n_builds == 1

    # The interaction strength does not
    likelihood.get_theory_vector_full({**PARAMETERS, "xi": 60.0})
    assert n_builds == 2


@pytest.mark.parametrize(
    "name, value",
    [
        ("LinPerturbations", HMemuLinearPerturbations),
        ("NonLinPerturbations", HMemuNonLinearPerturbations),
    ],
)
def test_other_perturbations_raise(name, value):
    with pytest.raises(ValueError, match=f"needs {name}="):
        _likelihood(**{name: value})
