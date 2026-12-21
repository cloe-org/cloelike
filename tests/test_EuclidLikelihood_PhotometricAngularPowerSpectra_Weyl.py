"""Tests of the Weyl photometric angular power spectra likelihoods.

They check how the Weyl likelihoods are put together: the physics of the Weyl
tracers and perturbations wrappers is tested in cloelib. Like the standard
photometric Cl tests, they use CAMB, HMcode2020Emu and euclidlib, and download
the example data from Zenodo.
"""

import euclidlib as el
import numpy as np
import pytest
import requests
from cloelib.cosmology.camb_cosmology import CAMBBackground
from cloelib.cosmology.HMcode2020Emu_cosmology import (
    HMemuLinearPerturbations,
    HMemuNonLinearPerturbations,
)

from cloelike.EuclidLikelihood_photo_Cls_Weyl import (
    EuclidLikelihood_2x2pt_Weyl,
    EuclidLikelihood_GCph_Weyl,
    EuclidLikelihood_GGL_Weyl,
)

Z_INI = 4.0  # upper end of the HMcode2020Emu redshift range

urls = {
    "nz_example.fits": "https://zenodo.org/records/15092862/files/nz_example.fits",
    "example-spectra.npy": "https://zenodo.org/records/17191365/files/example-spectra.fits",
    "example-mixmats.fits": "https://zenodo.org/records/17191365/files/example-mixmats.fits",
    "cov_GC.npz": "https://zenodo.org/records/17191365/files/cov_GC.npz",
    "cov_GGL.npz": "https://zenodo.org/records/17191365/files/cov_GGL.npz",
}


@pytest.fixture(scope="module")
def data_setup(tmp_path_factory):
    tmpdir = tmp_path_factory.mktemp("data")

    for filename, url in urls.items():
        r = requests.get(url)
        r.raise_for_status()
        with open(tmpdir / filename, "wb") as f:
            f.write(r.content)

    # nz_example.fits is in the Q1 PHZ format (fixed 3000-bin grid, no Z_STEP
    # header keys); euclidlib>=2026.11 defaults to the DR1 format.
    z_nz, nz_heracles = el.phz.redshift_distributions(
        tmpdir / "nz_example.fits", version="q1"
    )
    myz = np.linspace(1e-4, 3.0, 100)

    def normalize_and_resample(nz_dict, z_grid, z_target):
        nz_array = np.vstack([nz / np.trapezoid(nz, z_grid) for nz in nz_dict.values()])
        return np.array([np.interp(z_target, z_grid, nz) for nz in nz_array])

    dndz = normalize_and_resample(nz_heracles, z_nz, myz)
    return {
        "myz": myz,
        "dndz": dndz,
        "cells_binned": el.le3.pk_wl.angular_power_spectra(
            tmpdir / "example-spectra.npy"
        ),
        "mixmat_binned": el.le3.pk_wl.mixing_matrices(tmpdir / "example-mixmats.fits"),
        "covmat_gc": np.load(tmpdir / "cov_GC.npz")["arr_0"],
        "covmat_ggl": np.load(tmpdir / "cov_GGL.npz")["arr_0"],
    }


def build_data(ds, cov):
    """Likelihood data with the same n(z) for positions and shear."""
    return {
        "cells": ds["cells_binned"],
        "ells": ds["cells_binned"][("POS", "POS", 1, 1)].ell,
        "z_arr": ds["myz"],
        "cov": cov,
        "mixmat": ds["mixmat_binned"],
        "dndz_pos": ds["dndz"],
        "dndz_she": ds["dndz"],
    }


def build_settings_weyl(ds, **extra):
    settings = {
        "n_ell_bins": 32,
        "scale_cuts": {key: [4, 3000] for key in ds["cells_binned"]},
        "include_rsd": True,
        "z_ini": Z_INI,
        "galaxy_bias_model": "per_bin",
    }
    settings.update(extra)
    return settings


def make_like(cls, ds, cov, **extra_settings):
    return cls(
        data=build_data(ds, cov),
        settings=build_settings_weyl(ds, **extra_settings),
        Background=CAMBBackground,
        LinPerturbations=HMemuLinearPerturbations,
        NonLinPerturbations=HMemuNonLinearPerturbations,
        mode="coupled",
    )


@pytest.fixture(scope="module")
def weyl_params(data_setup):
    """Fiducial parameters with per-bin Weyl amplitudes, different in each bin."""
    n = data_setup["dndz"].shape[0]
    return {
        "H0": 70,
        "Omega_cdm0": 0.25,
        "Omega_b0": 0.05,
        "w0": -1,
        "wa": 0,
        "Omega_k0": 0,
        "ns": 0.96,
        "As": 2e-9,
        "alpha_s": 0.0,
        "mnu": 0.06,
        "gamma_MG": 0.545,
        "AIA": 1.0,
        "CIA": 0.0134,
        "EtaIA": 0.0,
        "z0IA": 0.0,
        "log10TAGN": 7.75,
        "N_mnu": 1,
        **{f"bhat_bin{i}": 0.5 + 0.1 * i for i in range(n)},
        **{f"Jhat_bin{i}": 0.3 + 0.02 * i for i in range(n)},
        **{f"magnification_bias_{i}": 0.0 for i in range(1, n + 1)},
        **{f"dz_pos_{i}": 0.0 for i in range(1, n + 1)},
        **{f"dz_shear_{i}": 0.0 for i in range(1, n + 1)},
        **{f"width_pos_{i}": 1.0 for i in range(1, n + 1)},
        **{f"width_shear_{i}": 1.0 for i in range(1, n + 1)},
        **{f"multiplicative_bias_{i}": 0.0 for i in range(1, n + 1)},
    }


@pytest.fixture(scope="module")
def like_gc(data_setup):
    return make_like(EuclidLikelihood_GCph_Weyl, data_setup, data_setup["covmat_gc"])


@pytest.fixture(scope="module")
def like_ggl(data_setup):
    return make_like(EuclidLikelihood_GGL_Weyl, data_setup, data_setup["covmat_ggl"])


@pytest.fixture(scope="module")
def like_2x2pt(data_setup):
    # Blocks ordered GGL, GCph (see EuclidLikelihood_2x2pt_Weyl); the
    # cross-covariance is left out, which is enough for these tests.
    cov_ggl, cov_gc = data_setup["covmat_ggl"], data_setup["covmat_gc"]
    cov = np.block(
        [
            [cov_ggl, np.zeros((cov_ggl.shape[0], cov_gc.shape[1]))],
            [np.zeros((cov_gc.shape[0], cov_ggl.shape[1])), cov_gc],
        ]
    )
    return make_like(EuclidLikelihood_2x2pt_Weyl, data_setup, cov)


@pytest.mark.parametrize("name", ["like_gc", "like_ggl", "like_2x2pt"])
def test_weyl_likelihood_loglike(request, weyl_params, name):
    """The Weyl GCph, GGL and 2x2pt likelihoods return a finite loglike."""
    like = request.getfixturevalue(name)
    val = like.loglike(weyl_params)
    assert isinstance(val, float)
    assert not np.isnan(val)
    assert not np.isinf(val)


def test_weyl_2x2pt_is_ggl_then_gcph(like_gc, like_ggl, like_2x2pt, weyl_params):
    """The 2x2pt theory vector is the GGL vector followed by the GCph vector.

    The block order follows from the inheritance order of the Weyl mixins
    (not covered by the tests of the standard classes) and must match the
    covariance, while a wrong order would still give a finite loglike.
    """
    theory_gc = like_gc.get_theory_vector_full(weyl_params)
    theory_ggl = like_ggl.get_theory_vector_full(weyl_params)
    theory_2x2pt = like_2x2pt.get_theory_vector_full(weyl_params)
    np.testing.assert_allclose(
        theory_2x2pt, np.concatenate([theory_ggl, theory_gc]), rtol=1e-10
    )


def test_weyl_z_ini_passed_on(like_ggl, weyl_params):
    """z_ini from the settings reaches both Weyl wrappers, and the standard
    perturbations they wrap are computed up to z_ini."""
    _, lp, nlp = like_ggl._get_perturbations(weyl_params)
    weyl_lp, weyl_nlp = like_ggl._get_Weyl_perturbations(weyl_params)
    assert weyl_lp.z_ini == Z_INI
    assert weyl_nlp.z_ini == Z_INI
    assert weyl_lp.base_perturbations is lp
    assert weyl_nlp.nonlinearperturbations is nlp
    assert np.max(lp.z) >= Z_INI
    assert np.max(nlp.z) >= Z_INI


def test_weyl_z_ini_required(data_setup, weyl_params):
    """Without z_ini in the settings, the theory cannot be computed."""
    like = make_like(EuclidLikelihood_GCph_Weyl, data_setup, data_setup["covmat_gc"])
    del like.settings["z_ini"]
    with pytest.raises(ValueError, match="z_ini must be set"):
        like.get_theory_vector_full(weyl_params)


@pytest.mark.parametrize("cls", [EuclidLikelihood_GCph_Weyl, EuclidLikelihood_GGL_Weyl])
def test_weyl_requires_per_bin_bias(data_setup, cls):
    """The Weyl likelihoods refuse galaxy bias models other than per_bin."""
    with pytest.raises(ValueError, match="per_bin"):
        make_like(cls, data_setup, data_setup["covmat_gc"], galaxy_bias_model="poly")


def test_weyl_ia_bias_conversion(like_ggl, weyl_params, data_setup):
    """The standard positions tracer of the IA term gets, in every bin,
    b1_photo_bin{i} = bhat_bin{i} / sigma8(z_eff,i)."""
    _, _, nlp = like_ggl._get_perturbations(weyl_params)
    tracer = like_ggl._get_pos_tracer(weyl_params, nlp)
    z, dndz = data_setup["myz"], data_setup["dndz"]
    for i in range(dndz.shape[0]):
        z_eff = np.trapezoid(z * dndz[i], z) / np.trapezoid(dndz[i], z)
        sigma8 = like_ggl.derived["sigma8_0"] * np.squeeze(
            nlp.growth_factor(np.array([z_eff]), np.array([0.1]))
        )
        np.testing.assert_allclose(
            tracer.nuisance_params[f"b1_photo_bin{i}"] * sigma8,
            weyl_params[f"bhat_bin{i}"],
            rtol=1e-2,
        )
    assert f"b1_photo_bin{dndz.shape[0]}" not in tracer.nuisance_params


def test_weyl_ggl_includes_ia_term(like_ggl, weyl_params):
    """The GGL theory contains the IA term once: it vanishes for AIA = 0 and
    is linear in AIA (the NLA amplitude)."""

    def theory(aia):
        return like_ggl.get_theory_vector_full(weyl_params | {"AIA": aia})

    theory_0 = theory(0.0)
    ia_1 = theory(1.0) - theory_0
    ia_2 = theory(2.0) - theory_0
    assert np.max(np.abs(ia_1)) > 1e-3 * np.max(
        np.abs(theory_0)
    )  # Checks that IA is at least 0.1% of lensing
    scale = np.max(np.abs(ia_1))
    np.testing.assert_allclose(ia_2, 2.0 * ia_1, rtol=1e-6, atol=1e-10 * scale)
