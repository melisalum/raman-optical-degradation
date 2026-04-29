from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils import basic_logger, ensure_dir, load_processed_split

LOGGER = basic_logger("phase1.export_to_csv")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXPORT_DIR = PROJECT_ROOT / "data" / "exported_csv"


def _feature_headers(n_features: int) -> list[str]:
    return [f"feature_{idx:04d}" for idx in range(n_features)]


def _export_split(split: str) -> None:
    x_data, y_data = load_processed_split(split, PROCESSED_DIR)

    spectra_df = pd.DataFrame(x_data, columns=_feature_headers(x_data.shape[1]))
    labels_df = pd.DataFrame(
        {
            "sample_id": [f"{split}_{idx:06d}" for idx in range(len(y_data))],
            "label_id": y_data,
        }
    )

    spectra_path = EXPORT_DIR / f"{split}_spectra.csv"
    labels_path = EXPORT_DIR / f"{split}_labels.csv"

    spectra_df.to_csv(spectra_path, index=False, float_format="%.10f")
    labels_df.to_csv(labels_path, index=False)

    LOGGER.info("Exported %s split: %s and %s", split, spectra_path.relative_to(PROJECT_ROOT), labels_path.relative_to(PROJECT_ROOT))


def _export_spectral_axis() -> None:
    axis_path = PROCESSED_DIR / "spectral_axis.npy"
    if not axis_path.exists():
        raise FileNotFoundError(f"Missing spectral axis file: {axis_path}")

    spectral_axis = np.load(axis_path, allow_pickle=False).reshape(-1)
    axis_df = pd.DataFrame(
        {
            "feature_index": np.arange(spectral_axis.size),
            "spectral_axis": spectral_axis,
        }
    )

    output_path = EXPORT_DIR / "spectral_axis.csv"
    axis_df.to_csv(output_path, index=False, float_format="%.10f")
    LOGGER.info("Exported spectral axis: %s", output_path.relative_to(PROJECT_ROOT))


def main() -> None:
    ensure_dir(EXPORT_DIR)

    for split in ["train", "val", "test"]:
        _export_split(split)

    _export_spectral_axis()
    LOGGER.info("CSV export complete.")


if __name__ == "__main__":
    main()
