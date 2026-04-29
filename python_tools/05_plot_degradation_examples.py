from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import basic_logger, ensure_dir

LOGGER = basic_logger("phase3.plot_degradation_examples")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPORTED_DIR = PROJECT_ROOT / "data" / "exported_csv"
CPP_OUTPUT_DIR = PROJECT_ROOT / "cpp" / "output"
DEGRADED_DIR = CPP_OUTPUT_DIR / "degraded"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def _load_axis() -> np.ndarray:
    axis_path = EXPORTED_DIR / "spectral_axis.csv"
    frame = pd.read_csv(axis_path)

    if "spectral_axis" in frame.columns:
        axis = frame["spectral_axis"].to_numpy(dtype=float)
    else:
        axis = frame.iloc[:, -1].to_numpy(dtype=float)

    return axis.reshape(-1)


def _load_first_spectrum(path: Path) -> np.ndarray:
    frame = pd.read_csv(path, nrows=1)
    if frame.empty:
        raise RuntimeError(f"No rows found in {path}")
    return frame.iloc[0].to_numpy(dtype=float)


def _plot_pair(
    spectral_axis: np.ndarray,
    baseline: np.ndarray,
    degraded: np.ndarray,
    baseline_label: str,
    degraded_label: str,
    title: str,
    output_file: Path,
) -> None:
    if spectral_axis.size != baseline.size or spectral_axis.size != degraded.size:
        raise RuntimeError("Axis and spectra lengths do not match for plotting")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(spectral_axis, baseline, label=baseline_label, linewidth=1.6)
    ax.plot(spectral_axis, degraded, label=degraded_label, linewidth=1.2)

    ax.set_title(title)
    ax.set_xlabel("Raman Shift (cm$^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_file, dpi=220)
    plt.close(fig)

    LOGGER.info("Saved figure: %s", output_file.relative_to(PROJECT_ROOT))


def main() -> None:
    ensure_dir(FIGURES_DIR)

    # Baseline comparison uses the original exported training spectrum.
    original_path = EXPORTED_DIR / "train_spectra.csv"
    preprocessed_path = CPP_OUTPUT_DIR / "preprocessed_train_spectra.csv"

    noise_path = DEGRADED_DIR / "noise" / "train_snr_10.csv"
    broadening_path = DEGRADED_DIR / "broadening" / "train_fwhm_8.csv"
    shift_path = DEGRADED_DIR / "wavelength_shift" / "train_shift_5.csv"
    throughput_path = DEGRADED_DIR / "throughput" / "train_throughput_25.csv"

    required_files = [
        original_path,
        preprocessed_path,
        noise_path,
        broadening_path,
        shift_path,
        throughput_path,
        EXPORTED_DIR / "spectral_axis.csv",
    ]

    missing = [path for path in required_files if not path.exists()]
    if missing:
        formatted = "\n".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        raise FileNotFoundError(f"Missing required files for degradation plots:\n{formatted}")

    spectral_axis = _load_axis()
    original = _load_first_spectrum(original_path)
    preprocessed = _load_first_spectrum(preprocessed_path)

    noisy = _load_first_spectrum(noise_path)
    broadened = _load_first_spectrum(broadening_path)
    shifted = _load_first_spectrum(shift_path)
    throughput = _load_first_spectrum(throughput_path)

    _plot_pair(
        spectral_axis,
        original,
        noisy,
        baseline_label="Original (train spectrum)",
        degraded_label="Noisy (SNR=10)",
        title="Raman Degradation Example: Detector Noise",
        output_file=FIGURES_DIR / "degradation_noise_example.png",
    )

    _plot_pair(
        spectral_axis,
        preprocessed,
        broadened,
        baseline_label="Preprocessed",
        degraded_label="Broadened (FWHM=8 cm^-1)",
        title="Raman Degradation Example: Spectral Broadening",
        output_file=FIGURES_DIR / "degradation_broadening_example.png",
    )

    _plot_pair(
        spectral_axis,
        preprocessed,
        shifted,
        baseline_label="Preprocessed",
        degraded_label="Shifted (+5 cm^-1)",
        title="Raman Degradation Example: Wavelength Shift",
        output_file=FIGURES_DIR / "degradation_shift_example.png",
    )

    _plot_pair(
        spectral_axis,
        preprocessed,
        throughput,
        baseline_label="Preprocessed",
        degraded_label="Throughput Loss (25%)",
        title="Raman Degradation Example: Throughput Loss",
        output_file=FIGURES_DIR / "degradation_throughput_example.png",
    )

    LOGGER.info("Phase 3 degradation plotting complete.")


if __name__ == "__main__":
    main()
