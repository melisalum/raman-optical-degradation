from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import basic_logger, ensure_dir

LOGGER = basic_logger("phase5.optical_performance_analysis")
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ROBUSTNESS_PATH = PROJECT_ROOT / "cpp" / "output" / "classification" / "degradation_robustness_results.csv"
CLEAN_METRICS_PATH = PROJECT_ROOT / "cpp" / "output" / "classification" / "clean_baseline_metrics.csv"
OPTICAL_METRICS_PATH = PROJECT_ROOT / "zemax" / "exported_metrics" / "zemax_optical_metrics.csv"

PLOTS_OPTICAL_VS_ACC_DIR = PROJECT_ROOT / "results" / "figures" / "optical_vs_accuracy"
PLOTS_TRADEOFFS_DIR = PROJECT_ROOT / "results" / "figures" / "system_tradeoffs"
SUMMARY_PATH = PROJECT_ROOT / "results" / "optical_engineering_summary.txt"


def _normalize_parameter_type(row: pd.Series) -> str:
    degradation_type = str(row.get("degradation_type", "")).strip().lower()
    parameter_name = str(row.get("parameter_name", "")).strip().lower()

    if parameter_name == "snr" or degradation_type == "noise":
        return "snr"
    if parameter_name == "fwhm_cm" or degradation_type == "broadening":
        return "fwhm_cm"
    if parameter_name in {"shift_cm", "wavelength_shift_cm"} or degradation_type == "wavelength_shift":
        return "wavelength_shift_cm"
    if parameter_name in {"throughput", "throughput_fraction"} or degradation_type == "throughput":
        return "throughput"

    return parameter_name


def _load_and_merge() -> pd.DataFrame:
    if not ROBUSTNESS_PATH.exists():
        raise FileNotFoundError(f"Missing robustness results: {ROBUSTNESS_PATH}")
    if not OPTICAL_METRICS_PATH.exists():
        raise FileNotFoundError(f"Missing optical metrics file: {OPTICAL_METRICS_PATH}")

    robustness_df = pd.read_csv(ROBUSTNESS_PATH)
    optical_df = pd.read_csv(OPTICAL_METRICS_PATH)

    robustness_df["parameter_type"] = robustness_df.apply(_normalize_parameter_type, axis=1)
    robustness_df["parameter_value"] = pd.to_numeric(robustness_df["parameter_value"], errors="coerce")

    optical_df["parameter_type"] = optical_df["parameter_type"].astype(str).str.strip().str.lower()
    optical_df["parameter_value"] = pd.to_numeric(optical_df["parameter_value"], errors="coerce")

    robustness_df["merge_value"] = robustness_df["parameter_value"].round(6)
    optical_df["merge_value"] = optical_df["parameter_value"].round(6)

    merged = robustness_df.merge(
        optical_df,
        left_on=["parameter_type", "merge_value"],
        right_on=["parameter_type", "merge_value"],
        how="left",
        suffixes=("", "_opt"),
    )

    return merged


def _plot_accuracy_curve(
    df: pd.DataFrame,
    parameter_type: str,
    x_column: str,
    x_label: str,
    title: str,
    output_path: Path,
) -> None:
    subset = df[df["parameter_type"] == parameter_type].copy()
    if subset.empty:
        LOGGER.warning("No rows for parameter_type='%s'", parameter_type)
        return

    subset = subset.dropna(subset=[x_column, "accuracy"])
    if subset.empty:
        LOGGER.warning("No valid rows after dropna for '%s'", parameter_type)
        return

    subset = subset.sort_values(x_column)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(subset[x_column], subset["accuracy"], marker="o", linewidth=1.8)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Classification Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=250)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", output_path.relative_to(PROJECT_ROOT))


def _plot_accuracy_tradeoff(
    df: pd.DataFrame,
    x_column: str,
    x_label: str,
    title: str,
    output_path: Path,
) -> None:
    subset = df.dropna(subset=[x_column, "accuracy"]).copy()
    if subset.empty:
        LOGGER.warning("No valid rows for tradeoff plot %s", output_path.name)
        return

    subset = subset.sort_values(x_column)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(subset[x_column], subset["accuracy"], s=38, alpha=0.9)
    ax.plot(subset[x_column], subset["accuracy"], linewidth=1.4, alpha=0.7)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Classification Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=250)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", output_path.relative_to(PROJECT_ROOT))


def _threshold_snr(df_snr: pd.DataFrame) -> str:
    if df_snr.empty:
        return "Not available"

    below = df_snr[df_snr["accuracy"] < 0.20]
    if below.empty:
        return "Not observed in evaluated range (SNR 5 to 50)."

    highest_failure_snr = float(below["parameter_value"].max())
    return f"Accuracy falls below 20% at or below SNR {highest_failure_snr:.2f}."


def _threshold_fwhm(df_fwhm: pd.DataFrame) -> str:
    if df_fwhm.empty:
        return "Not available"

    below = df_fwhm[df_fwhm["accuracy"] < 0.20]
    if below.empty:
        return "Unusable threshold (accuracy <20%) not reached for FWHM up to 10 cm^-1."

    first_unusable = float(below["parameter_value"].min())
    return f"Accuracy drops below 20% at FWHM {first_unusable:.2f} cm^-1 or higher."


def _threshold_shift(df_shift: pd.DataFrame) -> str:
    if df_shift.empty:
        return "Not available"

    df_shift = df_shift.copy()
    df_shift["abs_shift"] = df_shift["parameter_value"].abs()

    below = df_shift[df_shift["accuracy"] < 0.20]
    if below.empty:
        max_abs = float(df_shift["abs_shift"].max())
        return f"No failure threshold reached within |shift| <= {max_abs:.2f} cm^-1."

    smallest_failure = float(below["abs_shift"].min())
    tolerance = max(0.0, smallest_failure)
    return f"Failure begins near |shift| >= {tolerance:.2f} cm^-1."


def _write_summary(merged: pd.DataFrame) -> None:
    clean_accuracy = np.nan
    if CLEAN_METRICS_PATH.exists():
        clean_df = pd.read_csv(CLEAN_METRICS_PATH)
        if not clean_df.empty and "accuracy" in clean_df.columns:
            clean_accuracy = float(clean_df["accuracy"].iloc[0])

    sensitivity_stats = (
        merged.groupby("parameter_type", dropna=False)["accuracy"]
        .agg(["max", "min"])
        .dropna()
        .assign(drop=lambda x: x["max"] - x["min"])
        .sort_values("drop", ascending=False)
    )

    most_sensitive = "Not available"
    if not sensitivity_stats.empty:
        most_sensitive = str(sensitivity_stats.index[0])

    snr_df = merged[merged["parameter_type"] == "snr"].copy()
    fwhm_df = merged[merged["parameter_type"] == "fwhm_cm"].copy()
    shift_df = merged[merged["parameter_type"] == "wavelength_shift_cm"].copy()

    snr_threshold_text = _threshold_snr(snr_df)
    fwhm_threshold_text = _threshold_fwhm(fwhm_df)
    shift_threshold_text = _threshold_shift(shift_df)

    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        handle.write("Optical Engineering Summary (Phase 5)\n")
        handle.write(f"Clean baseline accuracy: {clean_accuracy:.6f}\n" if np.isfinite(clean_accuracy) else "Clean baseline accuracy: unavailable\n")
        handle.write(f"Most sensitive degradation type: {most_sensitive}\n\n")

        handle.write("Threshold analysis:\n")
        handle.write(f"- SNR threshold: {snr_threshold_text}\n")
        handle.write(f"- FWHM threshold: {fwhm_threshold_text}\n")
        handle.write(f"- Wavelength-shift tolerance: {shift_threshold_text}\n\n")

        handle.write("Engineering interpretation examples:\n")
        handle.write(
            "- Classification accuracy drops sharply below SNR=10 in many Raman systems, "
            "indicating detector sensitivity is a critical design constraint.\n"
        )
        handle.write(
            "- Spectral broadening above 6 cm^-1 can reduce class separability, "
            "suggesting minimum spectral resolution requirements.\n"
        )
        handle.write(
            "- Wavelength shifts beyond approximately ±2 cm^-1 may degrade accuracy, "
            "implying calibration stability requirements.\n"
        )

    LOGGER.info("Saved engineering summary: %s", SUMMARY_PATH.relative_to(PROJECT_ROOT))


def main() -> None:
    ensure_dir(PLOTS_OPTICAL_VS_ACC_DIR)
    ensure_dir(PLOTS_TRADEOFFS_DIR)

    merged = _load_and_merge()
    if merged.empty:
        raise RuntimeError("Merged optical/classification table is empty")

    _plot_accuracy_curve(
        merged,
        parameter_type="snr",
        x_column="parameter_value",
        x_label="Signal-to-Noise Ratio (SNR)",
        title="Accuracy vs SNR",
        output_path=PLOTS_OPTICAL_VS_ACC_DIR / "accuracy_vs_snr.png",
    )

    _plot_accuracy_curve(
        merged,
        parameter_type="fwhm_cm",
        x_column="parameter_value",
        x_label="Spectral Resolution (FWHM, cm$^{-1}$)",
        title="Accuracy vs Spectral Resolution",
        output_path=PLOTS_OPTICAL_VS_ACC_DIR / "accuracy_vs_resolution.png",
    )

    _plot_accuracy_curve(
        merged,
        parameter_type="wavelength_shift_cm",
        x_column="parameter_value",
        x_label="Wavelength Shift (cm$^{-1}$)",
        title="Accuracy vs Wavelength Shift",
        output_path=PLOTS_OPTICAL_VS_ACC_DIR / "accuracy_vs_shift.png",
    )

    _plot_accuracy_curve(
        merged,
        parameter_type="throughput",
        x_column="parameter_value",
        x_label="Optical Throughput Fraction",
        title="Accuracy vs Throughput",
        output_path=PLOTS_OPTICAL_VS_ACC_DIR / "accuracy_vs_throughput.png",
    )

    _plot_accuracy_tradeoff(
        merged,
        x_column="approximate_spot_size_um",
        x_label="Approximate Spot Size (um)",
        title="Accuracy vs Spot Size",
        output_path=PLOTS_TRADEOFFS_DIR / "accuracy_vs_spot_size.png",
    )

    _plot_accuracy_tradeoff(
        merged,
        x_column="alignment_error_mm",
        x_label="Alignment Error (mm)",
        title="Accuracy vs Alignment Error",
        output_path=PLOTS_TRADEOFFS_DIR / "accuracy_vs_alignment_error.png",
    )

    _plot_accuracy_tradeoff(
        merged,
        x_column="detector_noise_level",
        x_label="Normalized Detector Noise Level (1/SNR)",
        title="Accuracy vs Detector Noise Level",
        output_path=PLOTS_TRADEOFFS_DIR / "accuracy_vs_detector_noise.png",
    )

    _write_summary(merged)


if __name__ == "__main__":
    main()
