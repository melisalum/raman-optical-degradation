from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "zemax" / "exported_metrics" / "zemax_optical_metrics.csv"


def build_metric_rows() -> list[dict[str, float | str]]:
    """
    Build synthetic Zemax-style optical metrics.

    Mapping assumptions (engineering approximations):
    - detector_noise_level = 1 / SNR
      Represents normalized relative detector noise amplitude.
    - approximate_spot_size_um = 8 + 6 * FWHM(cm^-1)
      Heuristic relation linking optical blur to effective spot size.
    - alignment_error_mm = 0.4 * (1 - throughput)
      Heuristic coupling-loss proxy for alignment/efficiency degradation.
    """
    rows: list[dict[str, float | str]] = []

    parameter_space = {
        "snr": [50, 30, 20, 10, 5],
        "fwhm_cm": [2, 4, 6, 8, 10],
        "wavelength_shift_cm": [-5, -2, 0, 2, 5],
        "throughput": [1.0, 0.75, 0.5, 0.25],
    }

    counter = 1
    for parameter_type, values in parameter_space.items():
        for value in values:
            row: dict[str, float | str] = {
                "configuration_id": f"CFG_{counter:03d}",
                "parameter_type": parameter_type,
                "parameter_value": float(value),
                "approximate_spot_size_um": np.nan,
                "detector_noise_level": np.nan,
                "alignment_error_mm": np.nan,
            }

            if parameter_type == "snr":
                row["detector_noise_level"] = 1.0 / float(value)
            elif parameter_type == "fwhm_cm":
                row["approximate_spot_size_um"] = 8.0 + 6.0 * float(value)
            elif parameter_type == "throughput":
                row["alignment_error_mm"] = 0.4 * (1.0 - float(value))

            rows.append(row)
            counter += 1

    return rows


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(build_metric_rows())
    metrics_df.to_csv(OUTPUT_PATH, index=False, float_format="%.6f")

    print(f"Saved optical metrics: {OUTPUT_PATH}")
    print(f"Rows written: {len(metrics_df)}")


if __name__ == "__main__":
    main()
