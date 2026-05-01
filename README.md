# Raman Optical Sensitivity Analysis

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![Python](https://img.shields.io/badge/Python-3.x-3776AB)
![Raman Spectroscopy](https://img.shields.io/badge/Domain-Raman%20Spectroscopy-0A7E8C)

**C++/Python Raman spectroscopy pipeline for studying how optical system limitations affect spectral classification performance.**

## Overview
This project links Raman signal processing with optical-system sensitivity analysis:
- prepares Raman datasets in Python,
- runs dependency-free C++ preprocessing and classification,
- simulates optical degradation effects,
- quantifies how those effects change classification robustness.

Core question:
**How do optical system limitations affect Raman signal quality and analytical performance?**

## Data Source and Provenance
The dataset used here is the **RamanSPy bacteria dataset interface** (`ramanspy.datasets.bacteria`) and related split files (`X_reference.npy`, `y_reference.npy`, etc.).

- Data origin is documented by RamanSPy as the bacteria spectra from Ho et al. (2019).
- This repository does not claim ownership of the dataset.
- Data files are large and are typically kept local rather than versioned in Git.

## Pipeline Capability
- Local Raman dataset loading and conversion to numerical arrays.
- CSV export for C++ interoperability.
- Exploratory Raman plots (class distributions, mean spectra, PCA projections).
- C++ preprocessing and optical degradation simulation:
  - detector noise (SNR),
  - spectral broadening (FWHM),
  - wavelength shift,
  - throughput loss.
- C++ classifier robustness testing (nearest centroid + kNN).
- Optional Zemax/OpticStudio integration path for users with Windows + licensed OpticStudio.

## Current Results (Clean Test)
- 30-class Raman classification task.
- Best current clean model: kNN (C++).
- Clean test accuracy: **30.9%**.
- Random baseline: approximately **3.3%**.
- Macro F1: **0.244**.
- Weighted F1: **0.243**.

## Repository Structure
```text
raman-optical-degradation/
├── cpp/                         # C++ signal processing and classification
├── python_tools/                # Python loading, plotting, analysis
├── data/                        # Local data and exported CSV files
├── results/                     # Figures, metrics, summaries
├── zemax/                       # Optional OpticStudio integration path
└── docs/                        # Project documentation
```

## Setup
### 1. Python environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. C++ build
```bash
mkdir -p cpp/build
cd cpp/build
cmake ..
cmake --build .
cd ../..
```

## Run Instructions
From repository root:

1. Load local Raman dataset and save processed arrays
```bash
python python_tools/01_load_local_dataset.py
```

2. Export C++-friendly CSVs
```bash
python python_tools/02_export_to_csv.py
```

3. Generate exploratory plots
```bash
python python_tools/03_exploratory_plots.py
```

4. Train Python reference baseline (optional)
```bash
python python_tools/04_reference_model.py
```

5. Run C++ preprocessing + degradation + classification robustness
```bash
./cpp/build/raman_cpp_pipeline --train-limit 6000 --test-limit 1000 --classifier knn --k 3 --run-degradation-eval true
```

6. Plot robustness trends
```bash
python python_tools/06_plot_classification_robustness.py
python python_tools/07_optical_performance_analysis.py
```

7. Optional Zemax metrics ingestion (if real exported metrics exist)
```bash
python python_tools/07_ingest_zemax_metrics.py
```

## Key Output Locations
- C++ classification metrics: `cpp/output/classification/`
- Degradation sweeps: `cpp/output/degraded/`
- Figures: `results/figures/`
- Optical interpretation summary: `results/optical_engineering_summary.txt`

## Limitations
- Current degradation robustness is a controlled experiment; a strict held-out degraded test split is a recommended next step.
- Optical degradations are engineering approximations, not full physical optical simulations.
- Zemax integration is optional and template-based unless real OpticStudio exports are provided.

## Citations
If you use this repository, cite RamanSPy and the bacteria dataset source paper.

1. RamanSPy software paper:
   - Georgiev, D.; Pedersen, S. V.; Xie, R.; Fernández-Galiana, Á.; Stevens, M. M.; Barahona, M.
   - *RamanSPy: An open-source Python package for integrative Raman spectroscopy data analysis.*
   - **Analytical Chemistry** 2024, 96(21), 8492-8500.
   - DOI: `10.1021/acs.analchem.4c00383`

2. Bacteria dataset source:
   - Ho, C. S.; Jean, N.; Hogan, C. A.; et al.
   - *Rapid identification of pathogenic bacteria using Raman spectroscopy and deep learning.*
   - **Nature Communications** 2019, 10, 4927.
   - DOI: `10.1038/s41467-019-12898-9`

## Source Links
- RamanSPy documentation: [https://ramanspy.readthedocs.io/](https://ramanspy.readthedocs.io/)
- RamanSPy bacteria dataset docs: [https://ramanspy.readthedocs.io/en/latest/datasets.html](https://ramanspy.readthedocs.io/en/latest/datasets.html)
