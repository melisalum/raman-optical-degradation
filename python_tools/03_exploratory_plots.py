from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from utils import basic_logger, ensure_dir, load_processed_split

LOGGER = basic_logger("phase1.exploratory_plots")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
RNG = np.random.default_rng(42)


def _load_axis(n_features: int) -> np.ndarray:
    axis_path = PROCESSED_DIR / "spectral_axis.npy"
    if axis_path.exists():
        axis = np.load(axis_path, allow_pickle=False).reshape(-1)
        if axis.size == n_features:
            return axis
    return np.arange(n_features)


def _save_example_raw_spectra(x_train: np.ndarray, spectral_axis: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    n_examples = min(10, x_train.shape[0])
    sample_indices = RNG.choice(x_train.shape[0], size=n_examples, replace=False)

    for idx in sample_indices:
        ax.plot(spectral_axis, x_train[idx], alpha=0.7, linewidth=1.0)

    ax.set_title("Example Raw Raman Spectra")
    ax.set_xlabel("Raman Shift (cm$^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    output = FIGURES_DIR / "example_raw_spectra.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", output.relative_to(PROJECT_ROOT))


def _save_mean_spectra_by_class(x_train: np.ndarray, y_train: np.ndarray, spectral_axis: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    classes = np.unique(y_train)

    for class_id in classes:
        class_mask = y_train == class_id
        mean_spectrum = x_train[class_mask].mean(axis=0)
        ax.plot(spectral_axis, mean_spectrum, linewidth=1.5, label=f"Class {class_id}")

    ax.set_title("Mean Raman Spectrum by Class")
    ax.set_xlabel("Raman Shift (cm$^{-1}$)")
    ax.set_ylabel("Mean Intensity (a.u.)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    output = FIGURES_DIR / "mean_spectra_by_class.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", output.relative_to(PROJECT_ROOT))


def _save_class_distribution(all_labels: np.ndarray) -> None:
    classes, counts = np.unique(all_labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(classes.astype(str), counts, color="#2E6F95", edgecolor="black", linewidth=0.6)
    ax.set_title("Class Distribution")
    ax.set_xlabel("Class Label")
    ax.set_ylabel("Number of Spectra")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    output = FIGURES_DIR / "class_distribution.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", output.relative_to(PROJECT_ROOT))


def _save_pca_projection(all_spectra: np.ndarray, all_labels: np.ndarray) -> None:
    max_points = 4000
    if all_spectra.shape[0] > max_points:
        keep_indices = RNG.choice(all_spectra.shape[0], size=max_points, replace=False)
        x_plot = all_spectra[keep_indices]
        y_plot = all_labels[keep_indices]
    else:
        x_plot = all_spectra
        y_plot = all_labels

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_plot)

    pca = PCA(n_components=2, random_state=42)
    pca_points = pca.fit_transform(x_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))
    for class_id in np.unique(y_plot):
        class_mask = y_plot == class_id
        ax.scatter(
            pca_points[class_mask, 0],
            pca_points[class_mask, 1],
            s=14,
            alpha=0.75,
            label=f"Class {class_id}",
        )

    explained = pca.explained_variance_ratio_ * 100
    ax.set_title("PCA Projection of Raman Spectra")
    ax.set_xlabel(f"PC1 ({explained[0]:.2f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.2f}% variance)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()

    output = FIGURES_DIR / "pca_projection.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", output.relative_to(PROJECT_ROOT))


def main() -> None:
    ensure_dir(FIGURES_DIR)

    x_train, y_train = load_processed_split("train", PROCESSED_DIR)
    x_val, y_val = load_processed_split("val", PROCESSED_DIR)
    x_test, y_test = load_processed_split("test", PROCESSED_DIR)

    spectral_axis = _load_axis(n_features=x_train.shape[1])

    all_spectra = np.vstack([x_train, x_val, x_test])
    all_labels = np.concatenate([y_train, y_val, y_test])

    _save_example_raw_spectra(x_train, spectral_axis)
    _save_mean_spectra_by_class(x_train, y_train, spectral_axis)
    _save_class_distribution(all_labels)
    _save_pca_projection(all_spectra, all_labels)

    LOGGER.info("Exploratory plotting complete.")


if __name__ == "__main__":
    main()
