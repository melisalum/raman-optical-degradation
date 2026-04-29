# Raman Optical Sensitivity Analysis: Project Overview

## What the project is
This repository is a C++/Python Raman spectroscopy pipeline for quantifying how optical system behavior affects classification performance. It links data handling, signal degradation simulation, and model robustness evaluation in one reproducible workflow.

## Why Raman spectroscopy
Raman spectra encode biochemical and material fingerprints through peak positions and relative intensities. In practical systems, those signatures are sensitive to detector and optical limitations, so algorithm performance depends on both signal processing and instrument design.

## Why optical sensitivity matters
A model that performs well on clean spectra can fail when signal quality degrades. This project measures that sensitivity directly by applying controlled degradations and tracking changes in classification metrics, making optical constraints visible in downstream analytical performance.
