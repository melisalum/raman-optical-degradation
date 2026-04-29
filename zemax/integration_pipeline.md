# Optional Zemax/OpticStudio Integration Pipeline

This integration is optional and intended for users with:
- Windows
- licensed Ansys Zemax OpticStudio
- ZOS-API access enabled

## Workflow

```text
Zemax model (.ZMX/.ZOS)
  -> ZOS-API export script (Windows)
  -> zemax/exported_metrics/zemax_optical_metrics.csv
  -> Raman degradation mapping (Python ingest)
  -> Classification robustness analysis
  -> Optical engineering conclusions
```

## Steps
1. Prepare a Zemax model file (`.zmx` or `.zos`).
2. Configure `zemax/zos_api_python/example_config.json` with local Windows paths.
3. Run `zemax/zos_api_python/export_zemax_metrics.py` on Windows.
4. Confirm CSV exists at:
   - `zemax/exported_metrics/zemax_optical_metrics.csv`
5. Return to the main repo pipeline and run:
   - `python python_tools/07_ingest_zemax_metrics.py`

## Notes
- This repo does not claim Zemax was run unless that CSV was generated via the optional Windows workflow.
- `zemax/example_outputs/zemax_optical_metrics_example.csv` is example-only reference data.
