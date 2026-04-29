from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils import (
    basic_logger,
    ensure_dir,
    extract_spectral_array,
    find_dataset_root,
    save_npz_array,
)

LOGGER = basic_logger("phase1.load_local_dataset")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SEARCH_DIRS = [
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "bacteria",
    PROJECT_ROOT / "datasets",
    PROJECT_ROOT,
]
SKIP_PARTS = {".git", "__pycache__", ".venv"}


def _safe_rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _normalize_labels(labels: Any) -> np.ndarray:
    label_array = np.asarray(labels)
    if label_array.ndim == 0:
        label_array = label_array.reshape(1)
    if label_array.ndim > 1:
        if label_array.shape[1] > 1:
            label_array = np.argmax(label_array, axis=1)
        else:
            label_array = label_array.reshape(-1)

    # Keep string labels if conversion fails.
    try:
        return label_array.astype(int)
    except (TypeError, ValueError):
        return label_array.astype(str)


def _print_detected_files(search_roots: list[Path]) -> None:
    LOGGER.info("Searching local dataset locations...")
    for root in search_roots:
        if not root.exists() or not root.is_dir():
            LOGGER.info("Missing directory: %s", _safe_rel(root))
            continue

        LOGGER.info("Detected directory: %s", _safe_rel(root))
        paths = sorted(root.rglob("*"))
        if not paths:
            LOGGER.info("  (empty)")
            continue

        for item in paths:
            if any(part in SKIP_PARTS for part in item.parts):
                continue
            kind = "DIR " if item.is_dir() else "FILE"
            LOGGER.info("  %s %s", kind, _safe_rel(item))


def _extract_axis_from_obj(obj: Any) -> np.ndarray | None:
    if obj is None:
        return None

    if hasattr(obj, "spectral_axis"):
        axis = np.asarray(getattr(obj, "spectral_axis"))
        if axis.ndim == 1:
            return axis
    return None


def _attempt_ramanspy_loading(search_roots: list[Path]) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray | None, list[str] | None]:
    try:
        import ramanspy as rp
    except Exception as exc:
        LOGGER.warning("RamanSPy not available in environment: %s", exc)
        return {}, None, None

    for root in search_roots:
        if not root.exists() or not root.is_dir():
            continue

        LOGGER.info("Trying RamanSPy bacteria loader at: %s", _safe_rel(root))
        loaded: dict[str, Any] = {}
        for split in ["train", "val", "test", "labels"]:
            try:
                loaded[split] = rp.datasets.bacteria(split, folder=str(root))
                LOGGER.info("  RamanSPy loaded split '%s'", split)
            except Exception as exc:
                LOGGER.warning("  RamanSPy failed split '%s' at %s: %s", split, _safe_rel(root), exc)

        if not {"train", "val", "test"}.issubset(loaded):
            continue

        split_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        spectral_axis: np.ndarray | None = None

        try:
            for split_name in ["train", "val", "test"]:
                split_obj = loaded[split_name]
                if not isinstance(split_obj, (tuple, list)) or len(split_obj) < 2:
                    raise ValueError(f"Unexpected RamanSPy split format for '{split_name}'")

                spectra_obj, labels_obj = split_obj[0], split_obj[1]
                spectra_array = extract_spectral_array(spectra_obj)
                labels_array = _normalize_labels(labels_obj)

                if spectra_array.shape[0] != labels_array.shape[0]:
                    raise ValueError(
                        f"Sample/label mismatch in split '{split_name}': "
                        f"{spectra_array.shape[0]} vs {labels_array.shape[0]}"
                    )

                if spectral_axis is None:
                    spectral_axis = _extract_axis_from_obj(spectra_obj)

                split_arrays[split_name] = (spectra_array, labels_array)

            label_names = loaded.get("labels")
            if label_names is not None and isinstance(label_names, (list, tuple, np.ndarray)):
                label_names = [str(label) for label in label_names]
            else:
                label_names = None

            LOGGER.info("RamanSPy loading succeeded.")
            return split_arrays, spectral_axis, label_names
        except Exception as exc:
            LOGGER.warning("RamanSPy data extraction failed at %s: %s", _safe_rel(root), exc)

    return {}, None, None


def _collect_array_files(search_roots: list[Path]) -> list[Path]:
    array_files: list[Path] = []
    for root in search_roots:
        if not root.exists() or not root.is_dir():
            continue
        for file_path in root.rglob("*"):
            if any(part in SKIP_PARTS for part in file_path.parts):
                continue
            if file_path.is_file() and file_path.suffix.lower() in {".npy", ".npz", ".csv"}:
                array_files.append(file_path)
    return sorted(set(array_files))


def _select_file(files: list[Path], keywords: list[str]) -> Path | None:
    lower_map = {path.stem.lower(): path for path in files}

    for keyword in keywords:
        if keyword in lower_map:
            return lower_map[keyword]

    for keyword in keywords:
        for file_path in files:
            if keyword in file_path.stem.lower():
                return file_path

    return None


def _load_array(file_path: Path) -> np.ndarray:
    suffix = file_path.suffix.lower()
    if suffix == ".npy":
        return np.load(file_path, allow_pickle=False)
    if suffix == ".npz":
        with np.load(file_path, allow_pickle=False) as payload:
            key = "data" if "data" in payload else payload.files[0]
            return payload[key]
    if suffix == ".csv":
        frame = pd.read_csv(file_path)
        return frame.values
    raise ValueError(f"Unsupported file type: {file_path}")


def _attempt_fallback_loading(search_roots: list[Path]) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray | None, list[str] | None]:
    files = _collect_array_files(search_roots)
    if not files:
        return {}, None, None

    LOGGER.info("Fallback search found %d array-like files.", len(files))
    for file_path in files:
        LOGGER.info("  Candidate file: %s", _safe_rel(file_path))

    x_keys = {
        "train": ["x_train", "train_spectra", "train_x", "x_reference", "reference"],
        "val": ["x_val", "val_spectra", "val_x", "x_finetune", "finetune", "validation"],
        "test": ["x_test", "test_spectra", "test_x", "x_2019clinical", "2019clinical"],
    }
    y_keys = {
        "train": ["y_train", "train_labels", "train_y", "y_reference"],
        "val": ["y_val", "val_labels", "val_y", "y_finetune"],
        "test": ["y_test", "test_labels", "test_y", "y_2019clinical"],
    }

    split_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for split in ["train", "val", "test"]:
        x_path = _select_file(files, x_keys[split])
        y_path = _select_file(files, y_keys[split])

        if x_path is None or y_path is None:
            LOGGER.warning("Fallback missing file pair for split '%s'", split)
            continue

        try:
            x_raw = _load_array(x_path)
            y_raw = _load_array(y_path)
            x_data = extract_spectral_array(x_raw)
            y_data = _normalize_labels(y_raw)

            if x_data.shape[0] != y_data.shape[0]:
                raise ValueError(
                    f"Split '{split}' mismatch: X has {x_data.shape[0]} samples but y has {y_data.shape[0]}"
                )

            split_arrays[split] = (x_data, y_data)
            LOGGER.info("Fallback loaded split '%s' from %s and %s", split, _safe_rel(x_path), _safe_rel(y_path))
        except Exception as exc:
            LOGGER.warning("Failed to load fallback split '%s': %s", split, exc)

    axis_path = _select_file(files, ["wavenumbers", "wavenumber", "spectral_axis", "axis"])
    spectral_axis = None
    if axis_path is not None:
        try:
            spectral_axis = np.asarray(_load_array(axis_path)).reshape(-1)
            LOGGER.info("Loaded spectral axis from %s", _safe_rel(axis_path))
        except Exception as exc:
            LOGGER.warning("Failed loading spectral axis from %s: %s", _safe_rel(axis_path), exc)

    label_names = None
    label_file = _select_file(files, ["labels", "label_names", "class_labels"])
    if label_file is not None:
        try:
            label_values = np.asarray(_load_array(label_file)).reshape(-1)
            label_names = [str(value) for value in label_values]
        except Exception:
            label_names = None

    return split_arrays, spectral_axis, label_names


def _derive_missing_splits(split_arrays: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if "train" not in split_arrays:
        raise RuntimeError("No train split available. Cannot derive missing splits.")

    x_train, y_train = split_arrays["train"]

    if "val" not in split_arrays and "test" not in split_arrays:
        x_train_new, x_holdout, y_train_new, y_holdout = train_test_split(
            x_train,
            y_train,
            test_size=0.30,
            random_state=42,
            stratify=y_train,
        )
        x_val, x_test, y_val, y_test = train_test_split(
            x_holdout,
            y_holdout,
            test_size=0.50,
            random_state=42,
            stratify=y_holdout,
        )
        split_arrays["train"] = (x_train_new, y_train_new)
        split_arrays["val"] = (x_val, y_val)
        split_arrays["test"] = (x_test, y_test)
        LOGGER.warning("Derived both val and test splits from train data.")

    elif "val" not in split_arrays:
        x_train_new, x_val, y_train_new, y_val = train_test_split(
            x_train,
            y_train,
            test_size=0.20,
            random_state=42,
            stratify=y_train,
        )
        split_arrays["train"] = (x_train_new, y_train_new)
        split_arrays["val"] = (x_val, y_val)
        LOGGER.warning("Derived val split from train data.")

    elif "test" not in split_arrays:
        x_train_new, x_test, y_train_new, y_test = train_test_split(
            x_train,
            y_train,
            test_size=0.20,
            random_state=42,
            stratify=y_train,
        )
        split_arrays["train"] = (x_train_new, y_train_new)
        split_arrays["test"] = (x_test, y_test)
        LOGGER.warning("Derived test split from train data.")

    return split_arrays


def _save_processed_outputs(
    split_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    spectral_axis: np.ndarray | None,
    label_names: list[str] | None,
) -> None:
    ensure_dir(PROCESSED_DIR)

    for split_name in ["train", "val", "test"]:
        x_data, y_data = split_arrays[split_name]
        save_npz_array(PROCESSED_DIR / f"X_{split_name}.npz", x_data)
        np.save(PROCESSED_DIR / f"y_{split_name}.npy", y_data)

    n_features = split_arrays["train"][0].shape[1]
    if spectral_axis is None or spectral_axis.size != n_features:
        spectral_axis = np.arange(n_features)
        LOGGER.warning("Spectral axis unavailable or wrong length. Using feature index axis.")

    np.save(PROCESSED_DIR / "spectral_axis.npy", spectral_axis)

    unique_labels = np.unique(split_arrays["train"][1])
    if label_names is not None and len(label_names) == len(unique_labels):
        labels_frame = pd.DataFrame(
            {"label_id": unique_labels, "label_name": label_names}
        )
    else:
        labels_frame = pd.DataFrame(
            {"label_id": unique_labels, "label_name": [str(label) for label in unique_labels]}
        )

    labels_frame.to_csv(PROCESSED_DIR / "labels.csv", index=False)


def _print_split_stats(split_arrays: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    LOGGER.info("Final split summary:")
    for split_name in ["train", "val", "test"]:
        x_data, y_data = split_arrays[split_name]
        unique_vals, counts = np.unique(y_data, return_counts=True)
        class_count_text = ", ".join(f"{label}:{count}" for label, count in zip(unique_vals, counts))
        LOGGER.info("  %s -> X%s, y%s", split_name, x_data.shape, y_data.shape)
        LOGGER.info("  %s class counts -> %s", split_name, class_count_text)


def main() -> None:
    _print_detected_files(SEARCH_DIRS)

    detected_root = find_dataset_root(SEARCH_DIRS)
    if detected_root is None:
        raise RuntimeError("No dataset root directory detected.")
    LOGGER.info("Most likely dataset root: %s", _safe_rel(detected_root))

    split_arrays, spectral_axis, label_names = _attempt_ramanspy_loading(SEARCH_DIRS)

    if not split_arrays:
        LOGGER.warning("RamanSPy loading did not produce usable splits. Falling back to local CSV/NumPy parsing.")
        split_arrays, spectral_axis, label_names = _attempt_fallback_loading(SEARCH_DIRS)

    if not split_arrays:
        raise RuntimeError("Could not load any dataset splits from local files.")

    split_arrays = _derive_missing_splits(split_arrays)

    missing_after_derivation = [name for name in ["train", "val", "test"] if name not in split_arrays]
    if missing_after_derivation:
        raise RuntimeError(f"Missing required split(s) after loading: {missing_after_derivation}")

    _save_processed_outputs(split_arrays, spectral_axis, label_names)
    _print_split_stats(split_arrays)

    LOGGER.info("Saved processed outputs to: %s", _safe_rel(PROCESSED_DIR))
    LOGGER.info("Dataset loading and processing complete.")


if __name__ == "__main__":
    main()
