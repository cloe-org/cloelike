r"""Binned and splined dark energy models shared by the likelihoods.

The background and growth are those of the dark energy model, while its linear
spectrum is rescaled from a LCDM one with the same primordial and density
parameters. The likelihoods therefore build both cosmologies.
"""

import numpy as np

# Default smoothing of the bin edges, as a fraction of the narrower adjacent bin.
# The cloelib default is 0 (sharp bins).
DEFAULT_BIN_TRANSITION = 0.3

# Supported models, keyed by the name of their cloelib Background class.
#   module: cloelib module of the model
#   prefix: start of the names of its Background and perturbation classes
#   nodes: likelihood argument with the redshift bin edges or spline knots
#   values: sampled parameter with w or f_DE in those bins or at those knots
#   transition: likelihood argument with the smoothing of the bin edges
# The f_DE models also read ``w0_transition`` from the parameter dictionary.
DARK_ENERGY_MODELS = {
    "DEBinnedEoSBackground": {
        "module": "cloelib.cosmology.binned_wz_cosmology",
        "prefix": "DEBinnedEoS",
        "nodes": "zbin_edges",
        "values": "w_i",
        "transition": "w_transition",
    },
    "DEBinnedDensityBackground": {
        "module": "cloelib.cosmology.binned_fdez_cosmology",
        "prefix": "DEBinnedDensity",
        "nodes": "zbin_edges",
        "values": "fde_i",
        "transition": "fde_transition",
    },
    "DESplinedEoSBackground": {
        "module": "cloelib.cosmology.splined_wz_cosmology",
        "prefix": "DESplinedEoS",
        "nodes": "z_i",
        "values": "w_i",
        "transition": None,
    },
    "DESplinedDensityBackground": {
        "module": "cloelib.cosmology.splined_fdez_cosmology",
        "prefix": "DESplinedDensity",
        "nodes": "z_i",
        "values": "fde_i",
        "transition": None,
    },
}

# Parameters shared by the dark energy and LCDM backgrounds
SHARED_PARAMETERS = (
    "H0",
    "Omega_cdm0",
    "Omega_b0",
    "Omega_k0",
    "ns",
    "As",
    "mnu",
    "N_mnu",
)
DEFAULT_N_EFF = 3.044


def get_dark_energy_model(Background: type) -> dict:
    r"""Entry of ``DARK_ENERGY_MODELS`` for a Background class."""
    name = Background.__name__
    if name not in DARK_ENERGY_MODELS:
        raise ValueError(
            f"Background={name} is not a supported dark energy model; "
            f"choose one of {list(DARK_ENERGY_MODELS)}."
        )
    return DARK_ENERGY_MODELS[name]


def check_dark_energy_options(Background: type, **options) -> dict:
    r"""Check the fixed options of a dark energy model and set their defaults.

    Parameters
    ----------
    Background: type
        Background class of the dark energy model
    options: dict
        ``zbin_edges``, ``z_i``, ``w_transition`` and ``fde_transition`` as given
        to the likelihood. Those equal to ``None`` were not set.

    Returns
    -------
    options: dict
        Options to be passed to ``Background``
    """
    model = get_dark_energy_model(Background)
    options = {key: value for key, value in options.items() if value is not None}
    if model["nodes"] not in options:
        raise ValueError(f"{Background.__name__} requires {model['nodes']}.")
    unused = set(options) - {model["nodes"], model["transition"]}
    if unused:
        raise ValueError(f"{Background.__name__} does not use {sorted(unused)}.")

    options[model["nodes"]] = np.asarray(options[model["nodes"]], dtype=float)
    if model["transition"] is not None:
        options.setdefault(model["transition"], DEFAULT_BIN_TRANSITION)
    return options


def build_dark_energy_background(Background: type, options: dict, parameters: dict):
    r"""Background of the dark energy model.

    Parameters
    ----------
    Background: type
        Background class of the dark energy model
    options: dict
        Output of :func:`check_dark_energy_options`
    parameters: dict
        Parameter dictionary, containing ``w_i`` or ``fde_i`` and, for the
        f_DE models, optionally ``w0_transition``
    """
    model = get_dark_energy_model(Background)
    nodes = options[model["nodes"]]
    values = np.asarray(parameters[model["values"]], dtype=float)
    n_values = len(nodes) - 1 if model["nodes"] == "zbin_edges" else len(nodes)
    if values.shape != (n_values,):
        raise ValueError(
            f"{model['values']} has shape {values.shape}, expected {(n_values,)}."
        )
    kwargs = {model["values"]: values, **options}
    # w(z=0) of the f_DE models, fixed or sampled like any other parameter.
    # If absent, the default of the cloelib background is used.
    if model["values"] == "fde_i" and "w0_transition" in parameters:
        kwargs["w0_transition"] = parameters["w0_transition"]

    cosmology = {key: parameters[key] for key in SHARED_PARAMETERS}
    cosmology["N_eff"] = parameters.get("N_eff", DEFAULT_N_EFF)
    return Background(cosmology, **kwargs)


def build_lcdm_background(BackgroundLCDM: type, parameters: dict):
    r"""LCDM background with the parameters of the dark energy one.

    Parameters
    ----------
    BackgroundLCDM: type
        Background class taking ``w0`` and ``wa``
    parameters: dict
        Parameter dictionary
    """
    return BackgroundLCDM(
        **{key: parameters[key] for key in SHARED_PARAMETERS},
        w0=-1.0,
        wa=0.0,
        gamma_MG=parameters["gamma_MG"],
        alpha_s=parameters["alpha_s"],
    )
