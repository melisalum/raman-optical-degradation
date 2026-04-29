# Raman Optical Sensitivity Analysis

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![Python](https://img.shields.io/badge/Python-3.x-3776AB)
![Raman Spectroscopy](https://img.shields.io/badge/Domain-Raman%20Spectroscopy-0A7E8C)

**C++/Python Raman spectroscopy pipeline for studying how optical system limitations affect spectral classification performance.**

## 1. What this project does
This project processes Raman spectroscopy data, simulates instrument-level optical degradation, and measures how these effects impact downstream classification accuracy.

Core question:
**How do optical system limitations affect Raman signal quality and analytical performance?**

## 2. Why it matters
Raman model accuracy is not only a machine-learning problem; it is also constrained by detector noise, optical resolution, calibration stability, and system throughput. This repository connects optical effects directly to classification outcomes.

## 3. Pipeline overview
1. Load and standardize local Raman datasets in Python.
2. Export clean train/val/test CSV files for C++.
3. Preprocess spectra in a dependency-free C++17 pipeline.
4. Simulate optical degradations (noise, broadening, wavelength shift, throughput loss).
5. Train/evaluate C++ classifiers (nearest centroid and kNN).
6. Quantify robustness as degradation severity increases.
7. Optionally ingest real Zemax/OpticStudio metrics for optical interpretation.

## 4. Key results
- 30-class Raman classification task.
- kNN classifier implemented in C++.
- Clean test accuracy: **30.9%**.
- Random baseline: approximately **3.3%**.
- Macro F1: **0.244**.
- Weighted F1: **0.243**.

Important caveat:
Current degradation robustness is a controlled experiment using generated degraded spectra. A stricter held-out degraded test split is a recommended next step.

## 5. Optical degradation models
The C++ optical simulation layer includes:
- Detector noise / SNR loss.
- Spectral resolution loss / peak broadening.
- Wavelength calibration drift.
- Optical throughput / alignment loss.

These represent engineering approximations for sensitivity analysis, not full wave-optics simulation.

## 6. C++ classification robustness
The C++17 engine is dependency-free and includes:
- CSV loading and validation.
- Raman preprocessing (smoothing + normalization).
- Nearest centroid classifier.
- kNN classifier.
- Robustness scoring across degradation sweeps.

Main outputs are written to `cpp/output/classification/` and `cpp/output/degraded/`.

## 7. Optional Zemax/OpticStudio integration
The core project does **not** require Zemax.

For users with Windows + licensed Ansys Zemax OpticStudio, the repository includes an optional integration path:
- ZOS-API templates for Python and C++ export.
- A standard optical-metrics CSV schema.
- Ingestion scripts that map optical metrics into Raman robustness analysis.

This repository does **not** claim Zemax was run by default.

## 8. Repository structure
```text
raman-optical-degradation/
├── cpp/                         # C++ signal processing and classification
├── python_tools/                # Python loading, plotting, analysis
├── data/                        # Local data and exported CSV files
├── results/                     # Figures, metrics, summaries
├── zemax/                       # Optional OpticStudio integration path
└── docs/                        # Project documentation
```

## 9. How to run
Build C++ pipeline:
```bash
mkdir -p cpp/build
cd cpp/build
cmake ..
cmake --build .
cd ../..
```

Run C++ robustness pipeline:
```bash
./cpp/build/raman_cpp_pipeline --train-limit 6000 --test-limit 1000 --classifier knn --k 3 --run-degradation-eval true
```

Run Python plotting/analysis:
```bash
python python_tools/06_plot_classification_robustness.py
python python_tools/07_optical_performance_analysis.py
python python_tools/07_ingest_zemax_metrics.py
```

## 10. Current limitations
- Controlled degradation evaluation currently relies on generated degraded spectra rather than a fully held-out degraded test split.
- Classifiers are intentionally simple and dependency-free.
- Optical degradation physics are simplified approximations.
- Zemax integration is optional and template-based unless real exported metrics are provided.

## 11. Next steps
- Generate degraded validation/test sets directly for stricter robustness evaluation.
- Add stronger classifiers while keeping the C++ baseline interpretable.
- Expand Raman-specific preprocessing and feature engineering.
- Integrate real Zemax exports to tighten optical-to-ML traceability.
- Extend optical model with richer noise and instrument response behavior.
