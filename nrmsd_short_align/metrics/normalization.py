"""Identity and finite domain of the bundled short-chain RMSD scale."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


RMSD_SHORT_MIN_LENGTH = 4
RMSD_SHORT_MAX_LENGTH = 25
RMSD_SHORT_SCALE_ASSET = Path(__file__).with_name("assets") / "short_scales.npy"
RMSD_SHORT_NORMALIZATION_ID = "rmsd-short-scale-by-match-cardinality-v1"


def rmsd_short_fingerprint() -> str:
    return f"sha256:{sha256(RMSD_SHORT_SCALE_ASSET.read_bytes()).hexdigest()}"


__all__ = [
    "RMSD_SHORT_MAX_LENGTH",
    "RMSD_SHORT_MIN_LENGTH",
    "RMSD_SHORT_NORMALIZATION_ID",
    "RMSD_SHORT_SCALE_ASSET",
    "rmsd_short_fingerprint",
]
