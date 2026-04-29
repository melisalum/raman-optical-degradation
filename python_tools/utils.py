from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np


def basic_logger(name: str = "raman_phase1") -> logging.Logger:
    """Create a simple console logger for all Phase 1 scripts."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def ensure_dir(path: Path | str) -> Path:
    """Ensure a directory exists and return it as a Path object."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _score_dataset_dir(directory: Path) -> int:
    """Heuristic score to identify the most likely local dataset root."""
    score = 0
    keywords = [
        "x_train",
        "y_train",
        "x_val",
        "y_val",
        "x_test",
        "y_test",
        "x_reference",
        "y_reference",
        "x_finetune",
        "y_finetune",
        "wavenumber",
        "spectral_axis",
        "raman",
        "bacteria",
    ]

    for file_path in directory.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in {".npy", ".npz", ".csv", ".txt"}:
            continue

        score += 1
        stem = file_path.stem.lower()
        if any(keyword in stem for keyword in keywords):
            score += 3

    return score


def find_dataset_root(search_roots: Iterable[Path] | None = None) -> Path | None:
    """Find the most likely dataset root from known local locations."""
    if search_roots is None:
        project_root = Path(__file__).resolve().parents[1]
        search_roots = [
            project_root / "data" / "raw",
            project_root / "bacteria",
            project_root / "datasets",
            project_root,
        ]

    candidates = [Path(path) for path in search_roots if Path(path).exists() and Path(path).is_dir()]
    if not candidates:
        return None

    scored = sorted(((candidate, _score_dataset_dir(candidate)) for candidate in candidates), key=lambda x: x[1], reverse=True)
    best_path, best_score = scored[0]
    return best_path if best_score > 0 else candidates[0]


def extract_spectral_array(obj: object) -> np.ndarray:
    """
    Extract a spectral matrix from common container types.

    Expected output shape is (n_samples, n_features).
    """
    if obj is None:
        raise ValueError("Cannot extract spectral array from None")

    if isinstance(obj, np.ndarray):
        array = obj
    elif hasattr(obj, "spectral_data"):
        array = np.asarray(getattr(obj, "spectral_data"))
    elif isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            raise ValueError("Cannot extract spectral array from an empty list/tuple")
        array = np.asarray(obj)
    elif isinstance(obj, dict):
        for key in ("X", "x", "spectra", "spectral_data", "data"):
            if key in obj:
                return extract_spectral_array(obj[key])
        raise ValueError("Dictionary object does not contain a known spectra key")
    else:
        array = np.asarray(obj)

    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.ndim == 2:
        return array
    if array.ndim > 2:
        # Flatten all non-spectral dimensions into sample dimension.
        return array.reshape(-1, array.shape[-1])

    raise ValueError(f"Unsupported spectral array dimensions: {array.ndim}")


def save_npz_array(path: Path | str, array: np.ndarray) -> None:
    """Save an array to a compressed NPZ file under a stable key."""
    path = Path(path)
    ensure_dir(path.parent)
    np.savez_compressed(path, data=np.asarray(array))


def load_npz_array(path: Path | str) -> np.ndarray:
    """Load an array from NPZ (stable key first, fallback to first key)."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as payload:
        if "data" in payload:
            return payload["data"]
        first_key = payload.files[0]
        return payload[first_key]


def load_processed_split(split: str, processed_dir: Path | str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load one processed split from `data/processed`."""
    if processed_dir is None:
        project_root = Path(__file__).resolve().parents[1]
        processed_path = project_root / "data" / "processed"
    else:
        processed_path = Path(processed_dir)

    x_path = processed_path / f"X_{split}.npz"
    y_path = processed_path / f"y_{split}.npy"

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Missing processed split files: {x_path} and/or {y_path}")

    x_data = load_npz_array(x_path)
    y_data = np.load(y_path, allow_pickle=False)
    return x_data, y_data
