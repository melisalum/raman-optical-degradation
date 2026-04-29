# Results Summary

## Current classification results
- Task: 30-class Raman classification.
- Headline clean test accuracy: **30.9%**.
- Random baseline: approximately **3.3%**.
- Macro F1: **0.244**.
- Weighted F1: **0.243**.

This gap over random confirms that the pipeline captures class-discriminative Raman structure while remaining challenging and realistic.

## Diagnostic note
Train accuracy is tracked as a debugging signal for data/label integrity and model fit, but it is not used as the primary performance headline.

## Result file locations
- Clean/degradation metrics and confusion outputs: `cpp/output/classification/`
- Degradation sweep inputs/manifest: `cpp/output/degraded/`
- Plot outputs: `results/figures/`
- Optical interpretation summary: `results/optical_engineering_summary.txt`
