# Limitations and Next Steps

## Current limitations
- A held-out degraded test split is still needed for the strictest robustness validation.
- The C++ classifiers are intentionally simple to keep the baseline interpretable and dependency-free.
- Optical degradations are engineering approximations, not full physical forward models.
- Zemax integration is optional and template-based unless real OpticStudio exports are supplied.

## Recommended next steps
- Generate degraded validation/test splits directly from held-out data.
- Evaluate stronger classifiers alongside the current centroid/kNN baselines.
- Add richer Raman preprocessing (baseline correction, denoising variants, normalization studies).
- Incorporate real Zemax/OpticStudio optical metrics into the robustness mapping.
- Expand optical degradation models (combined effects, detector non-idealities, instrument response curves).
