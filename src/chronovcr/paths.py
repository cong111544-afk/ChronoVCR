"""Portable repository, data and run-directory resolution."""

from __future__ import annotations

import os
from pathlib import Path


def repository_root() -> Path:
    """Return the checked-out ChronoVCR repository root."""

    return Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Return the external data root or the repository-local default."""

    configured = os.environ.get("CHRONOVCR_DATA_ROOT")
    return Path(configured).expanduser().resolve() if configured else repository_root() / "data"


def run_root() -> Path:
    """Return the external run root or the repository-local default."""

    configured = os.environ.get("CHRONOVCR_RUN_ROOT")
    return Path(configured).expanduser().resolve() if configured else repository_root() / "experiments"

