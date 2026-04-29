from __future__ import annotations

import json
import os
from pathlib import Path

# Avoid OpenMP shared-memory issues in restricted environments.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from utils import basic_logger, ensure_dir, load_processed_split

LOGGER = basic_logger("phase1.reference_model")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }


def _choose_pca_components(x_scaled_train: np.ndarray) -> tuple[int, float]:
    max_components = min(100, x_scaled_train.shape[0], x_scaled_train.shape[1])
    probe = PCA(n_components=max_components, svd_solver="randomized", random_state=42)
    probe.fit(x_scaled_train)

    cumulative = np.cumsum(probe.explained_variance_ratio_)
    n95 = int(np.searchsorted(cumulative, 0.95) + 1)

    if cumulative[-1] < 0.95:
        chosen = max_components
        explained = float(cumulative[-1])
        LOGGER.warning(
            "95%% variance not reached with max 100 components; using %d components (%.4f explained variance).",
            chosen,
            explained,
        )
    else:
        chosen = min(n95, max_components)
        explained = float(cumulative[chosen - 1])

    return chosen, explained


def main() -> None:
    ensure_dir(METRICS_DIR)
    ensure_dir(FIGURES_DIR)

    x_train, y_train = load_processed_split("train", PROCESSED_DIR)
    x_val, y_val = load_processed_split("val", PROCESSED_DIR)
    x_test, y_test = load_processed_split("test", PROCESSED_DIR)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    n_components, explained_variance = _choose_pca_components(x_train_scaled)
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)

    x_train_pca = pca.fit_transform(x_train_scaled)
    x_val_pca = pca.transform(x_val_scaled)
    x_test_pca = pca.transform(x_test_scaled)

    classifier = LinearSVC(max_iter=5000, random_state=42)
    classifier.fit(x_train_pca, y_train)

    y_val_pred = classifier.predict(x_val_pca)
    y_test_pred = classifier.predict(x_test_pca)

    val_metrics = _compute_metrics(y_val, y_val_pred)
    test_metrics = _compute_metrics(y_test, y_test_pred)

    metrics_payload = {
        "model": "LinearSVC",
        "pca": {
            "n_components": int(n_components),
            "target_variance": 0.95,
            "explained_variance": explained_variance,
            "max_components": 100,
        },
        "validation": val_metrics,
        "test": test_metrics,
    }

    metrics_path = METRICS_DIR / "baseline_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)
    LOGGER.info("Saved metrics: %s", metrics_path.relative_to(PROJECT_ROOT))

    class_labels = np.unique(np.concatenate([y_train, y_val, y_test]))
    cm = confusion_matrix(y_test, y_test_pred, labels=class_labels)

    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{label}" for label in class_labels],
        columns=[f"pred_{label}" for label in class_labels],
    )
    cm_csv_path = METRICS_DIR / "confusion_matrix.csv"
    cm_df.to_csv(cm_csv_path, index=True)
    LOGGER.info("Saved confusion matrix CSV: %s", cm_csv_path.relative_to(PROJECT_ROOT))

    fig, ax = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
    display.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45)
    ax.set_title("Baseline Confusion Matrix (Test Split)")
    fig.tight_layout()
    cm_fig_path = FIGURES_DIR / "confusion_matrix.png"
    fig.savefig(cm_fig_path, dpi=220)
    plt.close(fig)
    LOGGER.info("Saved confusion matrix figure: %s", cm_fig_path.relative_to(PROJECT_ROOT))

    model_bundle = {
        "scaler": scaler,
        "pca": pca,
        "classifier": classifier,
        "class_labels": class_labels,
    }
    model_path = METRICS_DIR / "reference_model.joblib"
    joblib.dump(model_bundle, model_path)
    LOGGER.info("Saved model bundle: %s", model_path.relative_to(PROJECT_ROOT))

    LOGGER.info("Validation metrics: %s", val_metrics)
    LOGGER.info("Test metrics: %s", test_metrics)
    LOGGER.info("Baseline modeling complete.")


if __name__ == "__main__":
    main()
