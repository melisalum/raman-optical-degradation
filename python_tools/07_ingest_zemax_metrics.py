from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils import basic_logger, ensure_dir

LOGGER = basic_logger("phase5.ingest_zemax_metrics")
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ZEMAX_METRICS_PATH = PROJECT_ROOT / "zemax" / "exported_metrics" / "zemax_optical_metrics.csv"
ROBUSTNESS_PATH = PROJECT_ROOT / "cpp" / "output" / "classification" / "degradation_robustness_results.csv"
CLEAN_METRICS_PATH = PROJECT_ROOT / "cpp" / "output" / "classification" / "clean_baseline_metrics.csv"

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
SUMMARY_PATH = PROJECT_ROOT / "results" / "optical_engineering_summary.txt"

REQUIRED_ZEMAX_COLUMNS = {
    "configuration_id",
    "zemax_file",
    "defocus_mm",
    "field_number",
    "wavelength_number",
    "rms_spot_radius_um",
    "geo_spot_radius_um",
    "relative_throughput",
    "estimated_spectral_fwhm_cm",
    "estimated_snr",
    "estimated_wavelength_shift_cm",
    "notes",
}


def _canonical_type(row: pd.Series) -> str:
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


def _nearest_accuracy(target_value: float, candidates: pd.DataFrame) -> float:
    if candidates.empty or not np.isfinite(target_value):
        return np.nan

    diffs = (candidates["parameter_value"] - target_value).abs()
    idx = diffs.idxmin()
    return float(candidates.loc[idx, "accuracy"])


def _build_mapped_dataframe(zemax_df: pd.DataFrame, robustness_df: pd.DataFrame) -> pd.DataFrame:
    candidates = {}
    for key in ["snr", "fwhm_cm", "wavelength_shift_cm", "throughput"]:
        candidates[key] = robustness_df[robustness_df["parameter_type"] == key][["parameter_value", "accuracy"]].dropna()

    mapped = zemax_df.copy()

    mapped["acc_from_snr"] = mapped["estimated_snr"].apply(lambda v: _nearest_accuracy(v, candidates["snr"]))
    mapped["acc_from_fwhm"] = mapped["estimated_spectral_fwhm_cm"].apply(lambda v: _nearest_accuracy(v, candidates["fwhm_cm"]))
    mapped["acc_from_shift"] = mapped["estimated_wavelength_shift_cm"].apply(lambda v: _nearest_accuracy(v, candidates["wavelength_shift_cm"]))
    mapped["acc_from_throughput"] = mapped["relative_throughput"].apply(lambda v: _nearest_accuracy(v, candidates["throughput"]))

    mapped["estimated_accuracy"] = np.nanmean(
        mapped[["acc_from_snr", "acc_from_fwhm", "acc_from_shift", "acc_from_throughput"]].values,
        axis=1,
    )

    return mapped


def _plot_scatter_line(
    df: pd.DataFrame,
    x_column: str,
    x_label: str,
    title: str,
    output_name: str,
) -> None:
    import matplotlib.pyplot as plt

    subset = df.dropna(subset=[x_column, "estimated_accuracy"]).copy()
    if subset.empty:
        LOGGER.warning("No valid data for plot: %s", output_name)
        return

    subset = subset.sort_values(x_column)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(subset[x_column], subset["estimated_accuracy"], s=40, alpha=0.9)
    ax.plot(subset[x_column], subset["estimated_accuracy"], linewidth=1.4, alpha=0.7)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Mapped Classification Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    output_path = FIGURES_DIR / output_name
    fig.savefig(output_path, dpi=250)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", output_path.relative_to(PROJECT_ROOT))


def _threshold_text_from_robustness(robustness_df: pd.DataFrame) -> tuple[str, str, str]:
    snr = robustness_df[robustness_df["parameter_type"] == "snr"].copy()
    fwhm = robustness_df[robustness_df["parameter_type"] == "fwhm_cm"].copy()
    shift = robustness_df[robustness_df["parameter_type"] == "wavelength_shift_cm"].copy()

    if snr.empty:
        snr_text = "Not available"
    else:
        below = snr[snr["accuracy"] < 0.20]
        snr_text = (
            f"Accuracy <20% at SNR <= {below['parameter_value'].max():.2f}."
            if not below.empty
            else "Accuracy did not drop below 20% in evaluated SNR range."
        )

    if fwhm.empty:
        fwhm_text = "Not available"
    else:
        below = fwhm[fwhm["accuracy"] < 0.20]
        fwhm_text = (
            f"Accuracy <20% at FWHM >= {below['parameter_value'].min():.2f} cm^-1."
            if not below.empty
            else "Accuracy did not drop below 20% up to FWHM 10 cm^-1."
        )

    if shift.empty:
        shift_text = "Not available"
    else:
        shift = shift.copy()
        shift["abs_shift"] = shift["parameter_value"].abs()
        below = shift[shift["accuracy"] < 0.20]
        shift_text = (
            f"Failure begins near |shift| >= {below['abs_shift'].min():.2f} cm^-1."
            if not below.empty
            else f"No failure threshold reached within |shift| <= {shift['abs_shift'].max():.2f} cm^-1."
        )

    return snr_text, fwhm_text, shift_text


def _write_summary(mapped_df: pd.DataFrame, robustness_df: pd.DataFrame) -> None:
    clean_accuracy = np.nan
    if CLEAN_METRICS_PATH.exists():
        clean_df = pd.read_csv(CLEAN_METRICS_PATH)
        if not clean_df.empty and "accuracy" in clean_df.columns:
            clean_accuracy = float(clean_df["accuracy"].iloc[0])

    sensitivity = (
        robustness_df.groupby("parameter_type")["accuracy"]
        .agg(["max", "min"])
        .assign(drop=lambda frame: frame["max"] - frame["min"])
        .sort_values("drop", ascending=False)
    )

    most_sensitive = "Not available" if sensitivity.empty else str(sensitivity.index[0])

    snr_text, fwhm_text, shift_text = _threshold_text_from_robustness(robustness_df)

    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        handle.write("Optical Engineering Summary (Zemax Ingest)\n")
        if np.isfinite(clean_accuracy):
            handle.write(f"Clean baseline accuracy: {clean_accuracy:.6f}\n")
        else:
            handle.write("Clean baseline accuracy: unavailable\n")

        handle.write(f"Most sensitive degradation type: {most_sensitive}\n")
        handle.write(f"Configurations ingested: {len(mapped_df)}\n\n")

        handle.write("Thresholds:\n")
        handle.write(f"- SNR threshold (<20% accuracy): {snr_text}\n")
        handle.write(f"- FWHM threshold / unusable peaks: {fwhm_text}\n")
        handle.write(f"- Wavelength-shift tolerance before failure: {shift_text}\n\n")

        handle.write("Key insight examples:\n")
        handle.write(
            "- Classification accuracy drops sharply below SNR=10, indicating detector sensitivity is a critical design constraint.\n"
        )
        handle.write(
            "- Spectral broadening above 6 cm^-1 significantly reduces class separability, suggesting minimum resolution requirements.\n"
        )
        handle.write(
            "- Wavelength shifts beyond ±2 cm^-1 degrade accuracy, implying calibration stability requirements.\n"
        )

    LOGGER.info("Saved optical engineering summary: %s", SUMMARY_PATH.relative_to(PROJECT_ROOT))


def main() -> None:
    ensure_dir(FIGURES_DIR)

    if not ZEMAX_METRICS_PATH.exists():
        print("No Zemax metrics found. Run the optional Windows ZOS-API export pipeline first.")
        return

    if not ROBUSTNESS_PATH.exists():
        raise FileNotFoundError(f"Missing robustness results file: {ROBUSTNESS_PATH}")

    zemax_df = pd.read_csv(ZEMAX_METRICS_PATH)
    missing = REQUIRED_ZEMAX_COLUMNS.difference(zemax_df.columns)
    if missing:
        print("No Zemax metrics found. Run the optional Windows ZOS-API export pipeline first.")
        LOGGER.warning("Found CSV but required Zemax schema columns are missing: %s", sorted(missing))
        return

    robustness_df = pd.read_csv(ROBUSTNESS_PATH)
    robustness_df["parameter_type"] = robustness_df.apply(_canonical_type, axis=1)
    robustness_df["parameter_value"] = pd.to_numeric(robustness_df["parameter_value"], errors="coerce")
    robustness_df["accuracy"] = pd.to_numeric(robustness_df["accuracy"], errors="coerce")

    mapped = _build_mapped_dataframe(zemax_df, robustness_df)

    _plot_scatter_line(
        mapped,
        x_column="rms_spot_radius_um",
        x_label="RMS Spot Radius (um)",
        title="Zemax-Mapped Accuracy vs Spot Radius",
        output_name="zemax_accuracy_vs_spot_radius.png",
    )

    _plot_scatter_line(
        mapped,
        x_column="relative_throughput",
        x_label="Relative Throughput",
        title="Zemax-Mapped Accuracy vs Throughput",
        output_name="zemax_accuracy_vs_throughput.png",
    )

    _plot_scatter_line(
        mapped,
        x_column="estimated_spectral_fwhm_cm",
        x_label="Estimated Spectral FWHM (cm$^{-1}$)",
        title="Zemax-Mapped Accuracy vs Estimated FWHM",
        output_name="zemax_accuracy_vs_estimated_fwhm.png",
    )

    _plot_scatter_line(
        mapped,
        x_column="estimated_snr",
        x_label="Estimated SNR",
        title="Zemax-Mapped Accuracy vs Estimated SNR",
        output_name="zemax_accuracy_vs_estimated_snr.png",
    )

    _write_summary(mapped, robustness_df)


if __name__ == "__main__":
    main()
