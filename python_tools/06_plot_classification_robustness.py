from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import basic_logger, ensure_dir

LOGGER = basic_logger("phase4.plot_classification_robustness")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_DIR = PROJECT_ROOT / "cpp" / "output" / "classification"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def _prepare_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["parameter_value_num"] = pd.to_numeric(out["parameter_value"], errors="coerce")
    return out


def _plot_line(
    df: pd.DataFrame,
    degradation_type: str,
    x_label: str,
    title: str,
    output_name: str,
) -> None:
    subset = df[df["degradation_type"] == degradation_type].copy()
    if subset.empty:
        LOGGER.warning("No rows found for degradation type '%s'", degradation_type)
        return

    subset = _prepare_numeric(subset)
    subset = subset.dropna(subset=["parameter_value_num", "accuracy"])

    if subset.empty:
        LOGGER.warning("No numeric parameter values available for '%s'", degradation_type)
        return

    subset = subset.sort_values("parameter_value_num")

    x_vals = subset["parameter_value_num"].to_numpy(dtype=float)
    y_vals = subset["accuracy"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_vals, y_vals, marker="o", linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.25)

    y_min = max(0.0, float(np.min(y_vals)) - 0.05)
    y_max = min(1.0, float(np.max(y_vals)) + 0.05)
    if y_max <= y_min:
        y_max = min(1.0, y_min + 0.1)
    ax.set_ylim(y_min, y_max)

    fig.tight_layout()
    out_path = FIGURES_DIR / output_name
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", out_path.relative_to(PROJECT_ROOT))


def _plot_summary_bar(results: pd.DataFrame, clean_metrics_path: Path) -> None:
    summary = results.groupby("degradation_type", as_index=False)["accuracy"].mean()
    summary = summary.sort_values("accuracy", ascending=False)

    labels = summary["degradation_type"].tolist()
    values = summary["accuracy"].tolist()

    clean_acc = None
    if clean_metrics_path.exists():
        clean_df = pd.read_csv(clean_metrics_path)
        if not clean_df.empty and "accuracy" in clean_df.columns:
            clean_acc = float(clean_df["accuracy"].iloc[0])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values, color="#2E6F95", edgecolor="black", linewidth=0.6)

    if clean_acc is not None:
        ax.axhline(clean_acc, color="#A4243B", linestyle="--", linewidth=1.5, label="Clean baseline")
        ax.legend(loc="best")

    ax.set_title("Mean Accuracy by Degradation Type")
    ax.set_xlabel("Degradation Type")
    ax.set_ylabel("Mean Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path = FIGURES_DIR / "robustness_summary_bar.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", out_path.relative_to(PROJECT_ROOT))


def main() -> None:
    ensure_dir(FIGURES_DIR)

    results_path = CLASSIFICATION_DIR / "degradation_robustness_results.csv"
    clean_metrics_path = CLASSIFICATION_DIR / "clean_baseline_metrics.csv"

    if not results_path.exists():
        raise FileNotFoundError(f"Missing robustness results file: {results_path}")

    results = pd.read_csv(results_path)
    if results.empty:
        raise RuntimeError("Robustness results CSV is empty. Run Phase 4 first.")

    _plot_line(
        results,
        degradation_type="noise",
        x_label="SNR",
        title="Classification Accuracy vs Detector Noise (SNR)",
        output_name="accuracy_vs_snr.png",
    )

    _plot_line(
        results,
        degradation_type="broadening",
        x_label="FWHM (cm$^{-1}$)",
        title="Classification Accuracy vs Spectral Broadening",
        output_name="accuracy_vs_broadening.png",
    )

    _plot_line(
        results,
        degradation_type="wavelength_shift",
        x_label="Wavelength Shift (cm$^{-1}$)",
        title="Classification Accuracy vs Wavelength Shift",
        output_name="accuracy_vs_wavelength_shift.png",
    )

    _plot_line(
        results,
        degradation_type="throughput",
        x_label="Throughput Fraction",
        title="Classification Accuracy vs Throughput Loss",
        output_name="accuracy_vs_throughput.png",
    )

    _plot_summary_bar(results, clean_metrics_path)
    LOGGER.info("Phase 4 robustness plotting complete.")


if __name__ == "__main__":
    main()
