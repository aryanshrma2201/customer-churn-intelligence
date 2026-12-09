"""Small, dependency-light helpers shared across the project."""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np


class ChurnAppError(Exception):
    """Base class for expected, user-presentable errors."""


class DatasetNotFoundError(ChurnAppError):
    """The dataset file does not exist."""


class DatasetFormatError(ChurnAppError):
    """The dataset could not be parsed or is empty."""


class DatasetValidationError(ChurnAppError):
    """The dataset is readable but violates the required schema."""


class MissingArtifactsError(ChurnAppError):
    """One or more required model artifacts are missing."""

    def __init__(self, missing: list[str], directory: Path) -> None:
        self.missing = missing
        self.directory = directory
        super().__init__(
            f"Missing model artifacts in '{directory}': {', '.join(missing)}"
        )


class ModelLoadError(ChurnAppError):
    """Artifacts exist but could not be loaded."""


class PredictionError(ChurnAppError):
    """Input data was invalid or inference failed."""


def get_logger(name: str = "churn") -> logging.Logger:
    """Return a configured logger (stderr, one handler only)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_json(data: Any, path: Path) -> None:
    """Write ``data`` as pretty JSON (creating parent folders)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)


def load_json(path: Path) -> Any:
    """Read a JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, used to record which dataset a model was trained on."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifacts_token(directory: Path, names: tuple[str, ...]) -> str:
    """Cheap fingerprint (name + mtime + size) used as a Streamlit cache key."""
    parts: list[str] = []
    for name in names:
        path = Path(directory) / name
        if path.exists():
            stat = path.stat()
            parts.append(f"{name}:{stat.st_mtime_ns}:{stat.st_size}")
        else:
            parts.append(f"{name}:missing")
    return "|".join(parts)


def format_percent(value: float, digits: int = 1) -> str:
    """0.1234 -> '12.3%'."""
    return f"{value * 100:.{digits}f}%"
