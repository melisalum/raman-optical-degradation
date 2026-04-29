# Methodology

## Dataset loading
- Local Raman dataset files are discovered and loaded with Python tools.
- Processed arrays are exported to consistent CSV files for cross-language compatibility.
- No internet downloads are required by the project pipeline.

## Preprocessing
- Spectra are represented in C++ as fixed-length vectors with label metadata.
- Baseline preprocessing includes moving-average smoothing and L2 normalization.
- CSV parsing includes header handling, whitespace tolerance, and shape checks.

## Optical degradation simulation
- Detector noise: Gaussian noise based on target SNR.
- Spectral broadening: Gaussian convolution approximation of reduced resolution.
- Wavelength shift: interpolation-based axis shift to mimic calibration drift.
- Throughput loss: multiplicative intensity scaling to mimic collection/efficiency loss.

## C++ classifier
- Nearest centroid classifier provides an interpretable baseline.
- kNN classifier provides a stronger non-parametric baseline without external dependencies.
- Classifier selection is configurable by CLI arguments.

## Robustness evaluation
- Train on clean/preprocessed spectra.
- Evaluate on clean test spectra and degraded spectra sweeps.
- Report accuracy, macro F1, weighted F1, confusion matrix, and comparison tables.
