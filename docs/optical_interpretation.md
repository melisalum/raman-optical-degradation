# Optical Interpretation

This project maps model robustness to physically meaningful Raman instrument factors.

## Parameter mapping
- SNR ↔ detector/electronics noise.
- FWHM ↔ spectral resolution and optical blur.
- Throughput ↔ alignment quality and collection efficiency.
- Wavelength shift ↔ laser stability and calibration drift.

## Engineering meaning
- Lower SNR reduces effective contrast of Raman peaks and increases class overlap.
- Larger FWHM blurs nearby spectral features, reducing class separability.
- Throughput loss weakens signal and can amplify noise sensitivity.
- Wavelength shift offsets peak positions, stressing calibration tolerance.

## Design relevance
This mapping connects optical subsystem behavior to classification outcomes, enabling requirements-oriented reasoning:
- required detector performance,
- minimum effective spectral resolution,
- calibration tolerance bounds,
- acceptable throughput margins.
