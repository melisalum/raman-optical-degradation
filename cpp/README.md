# C++ Raman Signal Pipeline

## Purpose
Dependency-free C++17 Raman pipeline for:
- CSV loading of spectra/labels/spectral axis.
- Spectral preprocessing.
- Optical degradation simulation.
- Nearest-centroid and kNN classification robustness evaluation.

## Build
From repository root:

```bash
mkdir -p cpp/build
cd cpp/build
cmake ..
cmake --build .
cd ../..
```

## Run
```bash
./cpp/build/raman_cpp_pipeline --train-limit 6000 --test-limit 1000 --classifier knn --k 3 --run-degradation-eval true
```

## Pipeline components
- `CsvLoader`: robust CSV parsing for Raman spectra and labels.
- `Preprocessing`: smoothing and normalization operations.
- `OpticalDegradation`: SNR noise, broadening, shift, throughput perturbations.
- `NearestCentroidClassifier` and `KNNClassifier`: dependency-free baselines.
- `Evaluation`: accuracy/F1/confusion metrics and CSV outputs.

## Core outputs
- `cpp/output/preprocessed_train_spectra.csv`
- `cpp/output/degraded/degradation_manifest.csv`
- `cpp/output/classification/clean_baseline_metrics.csv`
- `cpp/output/classification/model_comparison.csv`
- `cpp/output/classification/degradation_robustness_results.csv`
- `cpp/output/classification/degradation_robustness_summary.txt`
