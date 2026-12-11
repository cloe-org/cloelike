import numpy as np
import pytest

from cloelike.EuclidLikelihood_photo_2pcf import (
    EuclidLikelihood_3x2pt,
    EuclidLikelihood_GGL,
    EuclidLikelihood_WL,
)

THETA = np.array([3.0, 6.0, 12.0, 24.0, 48.0])
N_THETA = THETA.size
N_BINS = 2
GGL_KEYS = [("POS", "SHE", i, j) for i in (1, 2) for j in (1, 2)]
WL_KEYS = [("SHE", "SHE", 1, 1), ("SHE", "SHE", 1, 2), ("SHE", "SHE", 2, 2)]
GC_KEYS = [("POS", "POS", 1, 1), ("POS", "POS", 1, 2), ("POS", "POS", 2, 2)]
SIGMA_CRIT_INV = np.array([[1.0, 2.0], [0.5, 3.0]])
NO_CUT = [0.0, 1.0e4]


def random_covariance(n, seed):
    """Random correlated covariance with gamma_t-like amplitudes."""
    a = np.random.default_rng(seed).normal(size=(n, n))
    return 1.0e-9 * (a @ a.T / n + np.eye(n))


def templates(sigma_crit_inv=None):
    """Point-mass templates of the gamma_t block, one column per pair or per lens bin."""
    theta_m2 = np.radians(THETA / 60) ** -2
    n_templates = len(GGL_KEYS) if sigma_crit_inv is None else N_BINS
    u = np.zeros((len(GGL_KEYS) * N_THETA, n_templates))
    for k, (_, _, i, j) in enumerate(GGL_KEYS):
        rows = slice(k * N_THETA, (k + 1) * N_THETA)
        if sigma_crit_inv is None:
            u[rows, k] = theta_m2
        else:
            u[rows, i - 1] = theta_m2 * sigma_crit_inv[i - 1, j - 1]
    return u


def base_data(cov):
    nz = np.ones((N_BINS, 4))
    return {
        "theta": THETA,
        "z_arr": np.linspace(0.1, 1.0, 4),
        "dndz_pos": nz,
        "dndz_she": nz,
        "cov": cov,
    }


def ggl_likelihood(data_vector, theory, cov, point_mass, scale_cuts=None):
    """GGL 2PCF likelihood on `data_vector`, with the theory fixed to `theory`."""
    data = base_data(cov)
    data["2pcf"] = {
        key: np.array([data_vector[k * N_THETA : (k + 1) * N_THETA], np.zeros(N_THETA)])
        for k, key in enumerate(GGL_KEYS)
    }
    settings = {"scale_cuts": scale_cuts or {key: NO_CUT for key in GGL_KEYS}}
    if point_mass is not None:
        settings["point_mass_marginalisation"] = point_mass
    like = EuclidLikelihood_GGL(
        data=data,
        settings=settings,
        Background=None,
        LinPerturbations=None,
        NonLinPerturbations=None,
    )
    like.get_theory_vector_full = lambda parameters: theory
    return like


def chi2(like):
    return -2 * like.loglike({})


@pytest.fixture
def ggl_setup():
    n = len(GGL_KEYS) * N_THETA
    theory = np.tile(1.0e-3 * (THETA / 3.0) ** -0.8, len(GGL_KEYS))
    cov = random_covariance(n, seed=1)
    amplitude = 1.0e-4 / np.radians(THETA[0] / 60) ** -2
    return theory, cov, amplitude


@pytest.mark.parametrize("point_mass", [None, False])
def test_point_mass_off_gives_standard_chi2(ggl_setup, point_mass):
    """Without the setting, or with False, chi2 uses the plain inverse covariance."""
    theory, cov, amplitude = ggl_setup
    data_vector = theory + templates() @ np.full(len(GGL_KEYS), amplitude)
    like = ggl_likelihood(data_vector, theory, cov, point_mass)
    diff = data_vector - theory
    np.testing.assert_allclose(
        chi2(like), diff @ np.linalg.solve(cov, diff), rtol=1e-10
    )


@pytest.mark.parametrize(
    "point_mass, sigma_crit_inv",
    [(True, None), ({"sigma_crit_inv": SIGMA_CRIT_INV}, SIGMA_CRIT_INV)],
)
def test_point_mass_removes_injected_terms(ggl_setup, point_mass, sigma_crit_inv):
    """Injected B / theta^2 terms of the template shape give chi2 = 0."""
    theory, cov, amplitude = ggl_setup
    u = templates(sigma_crit_inv)
    amplitudes = amplitude * np.linspace(0.5, 1.5, u.shape[1])
    data_vector = theory + u @ amplitudes
    assert chi2(ggl_likelihood(data_vector, theory, cov, False)) > 10
    np.testing.assert_allclose(
        chi2(ggl_likelihood(data_vector, theory, cov, point_mass)), 0, atol=1e-8
    )


def test_point_mass_per_lens_bin_keeps_free_pairs(ggl_setup):
    """Per-lens-bin templates do not absorb independent per-pair amplitudes."""
    theory, cov, amplitude = ggl_setup
    amplitudes = amplitude * np.array([1.0, -1.0, 0.5, 2.0])
    data_vector = theory + templates() @ amplitudes
    like = ggl_likelihood(data_vector, theory, cov, {"sigma_crit_inv": SIGMA_CRIT_INV})
    assert chi2(like) > 1


@pytest.mark.parametrize("sigma_crit_inv", [None, SIGMA_CRIT_INV])
def test_point_mass_prior_matches_direct_inverse(ggl_setup, sigma_crit_inv):
    """With a finite prior and scale cuts, chi2 uses (C + sigma^2 U U^T)^-1."""
    theory, cov, amplitude = ggl_setup
    rng = np.random.default_rng(2)
    data_vector = theory + rng.normal(scale=3.0e-5, size=theory.size)
    scale_cuts = {key: [5.0, 1.0e4] for key in GGL_KEYS}
    scale_cuts[GGL_KEYS[1]] = [1.0e3, 1.0e4]
    point_mass = {"prior_sigma": amplitude}
    if sigma_crit_inv is not None:
        point_mass["sigma_crit_inv"] = sigma_crit_inv
    like = ggl_likelihood(data_vector, theory, cov, point_mass, scale_cuts)
    mask = like.get_masking_vector_cached()
    u = templates(sigma_crit_inv)[mask]
    diff = (data_vector - theory)[mask]
    expected = diff @ np.linalg.solve(cov[mask][:, mask] + amplitude**2 * u @ u.T, diff)
    np.testing.assert_allclose(chi2(like), expected, rtol=1e-8)


def test_point_mass_flat_prior_with_pair_removed_by_cuts(ggl_setup):
    """A pair removed by the scale cuts does not make the marginalisation singular."""
    theory, cov, amplitude = ggl_setup
    data_vector = theory + templates() @ np.full(len(GGL_KEYS), amplitude)
    scale_cuts = {key: NO_CUT for key in GGL_KEYS}
    scale_cuts[GGL_KEYS[2]] = [1.0e3, 1.0e4]
    like = ggl_likelihood(data_vector, theory, cov, True, scale_cuts)
    np.testing.assert_allclose(chi2(like), 0, atol=1e-8)


def test_point_mass_templates_on_gamma_t_block_of_3x2pt():
    """In 3x2pt the templates act on the gamma_t rows only."""
    rng = np.random.default_rng(3)
    n_wl = 2 * len(WL_KEYS) * N_THETA
    n_ggl = len(GGL_KEYS) * N_THETA
    n = n_wl + n_ggl + len(GC_KEYS) * N_THETA
    data = base_data(random_covariance(n, seed=4))
    data["2pcf"] = {key: rng.normal(size=(2, 2, N_THETA)) for key in WL_KEYS}
    data["2pcf"].update({key: rng.normal(size=(2, N_THETA)) for key in GGL_KEYS})
    data["2pcf"].update({key: rng.normal(size=N_THETA) for key in GC_KEYS})
    scale_cuts = {key: NO_CUT * 2 for key in WL_KEYS}
    scale_cuts.update({key: NO_CUT for key in GGL_KEYS + GC_KEYS})
    like = EuclidLikelihood_3x2pt(
        data=data,
        settings={"scale_cuts": scale_cuts, "point_mass_marginalisation": True},
        Background=None,
        LinPerturbations=None,
        NonLinPerturbations=None,
    )
    rows = np.flatnonzero(like.get_point_mass_templates_full().any(axis=1))
    np.testing.assert_array_equal(rows, np.arange(n_wl, n_wl + n_ggl))
    injected = np.zeros(n)
    injected[n_wl : n_wl + n_ggl] = templates() @ np.full(len(GGL_KEYS), 1.0e-10)
    theory = like.get_data_vector_full() - injected
    like.get_theory_vector_full = lambda parameters: theory
    np.testing.assert_allclose(chi2(like), 0, atol=1e-8)


def test_point_mass_needs_gamma_t():
    """Switching the marginalisation on without gamma_t raises an error."""
    data = base_data(random_covariance(2 * len(WL_KEYS) * N_THETA, seed=5))
    data["2pcf"] = {key: np.zeros((2, 2, N_THETA)) for key in WL_KEYS}
    like = EuclidLikelihood_WL(
        data=data,
        settings={
            "scale_cuts": {key: NO_CUT * 2 for key in WL_KEYS},
            "point_mass_marginalisation": True,
        },
        Background=None,
        LinPerturbations=None,
        NonLinPerturbations=None,
    )
    with pytest.raises(ValueError, match="gamma_t"):
        like.get_covariance_matrix_masked_inv()
