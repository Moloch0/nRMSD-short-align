from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..calibration import write_scale_asset


PARAMETER_PATH = Path(__file__).with_name("assets") / "short_parameters.json"
ASSET_PATH = Path(__file__).with_name("assets") / "short_scales.npy"
_PARAMETERS = json.loads(PARAMETER_PATH.read_text(encoding="utf-8"))
SHORT_MIN_LENGTH, SHORT_MAX_LENGTH = (
    int(value) for value in _PARAMETERS["length_range"]
)
SHORT_SCALE_AMPLITUDE = float(_PARAMETERS["amplitude_A"])
LOG_LENGTH_KNOTS = np.asarray(
    _PARAMETERS["knots_log_length_minus_one"],
    dtype=np.float64,
)
RELATIVE_LOG_SCALE_KNOTS = np.asarray(
    _PARAMETERS["knot_values_relative_log_scale"],
    dtype=np.float64,
)


def build_short_scale_array() -> np.ndarray:
    """Generate the calibrated nRMSD-short scale array from spline parameters."""
    lengths = np.arange(SHORT_MIN_LENGTH, SHORT_MAX_LENGTH + 1, dtype=np.float64)
    spline = PchipInterpolator(LOG_LENGTH_KNOTS, RELATIVE_LOG_SCALE_KNOTS)
    values = SHORT_SCALE_AMPLITUDE * np.exp(spline(np.log(lengths - 1.0)))
    return np.asarray(values, dtype=np.float32)


def write_short_scale_asset(path: str | Path = ASSET_PATH) -> Path:
    return write_scale_asset(path, build_short_scale_array())


__all__ = [
    "ASSET_PATH",
    "LOG_LENGTH_KNOTS",
    "PARAMETER_PATH",
    "RELATIVE_LOG_SCALE_KNOTS",
    "SHORT_MAX_LENGTH",
    "SHORT_MIN_LENGTH",
    "SHORT_SCALE_AMPLITUDE",
    "build_short_scale_array",
    "write_short_scale_asset",
]
