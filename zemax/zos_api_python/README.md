# ZOS-API Python Export (Windows Only)

## Purpose
Export real optical metrics from OpticStudio model configurations into:
- `zemax/exported_metrics/zemax_optical_metrics.csv`

This script is a template and includes guarded TODO sections where API details may vary by OpticStudio version/model setup.

## Requirements
- Windows
- licensed Ansys Zemax OpticStudio
- ZOS-API available
- Python with `pythonnet`

Install helper packages:

```bash
pip install -r requirements_zemax.txt
```

## Configure
Edit `example_config.json` with local Windows paths:
- `opticstudio_install_dir`
- `zemax_file_path`
- `output_csv`

## Run

```bash
python export_zemax_metrics.py --config example_config.json
```

## Notes
- The script fails with explicit setup instructions if ZOS-API binding fails.
- The script does not emit synthetic/fake metrics.
- Complete extraction may require adapting TODO sections to your model and OpticStudio API version.
