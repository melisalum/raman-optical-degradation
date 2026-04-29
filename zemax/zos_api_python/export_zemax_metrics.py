from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "configuration_id",
    "zemax_file",
    "defocus_mm",
    "field_number",
    "wavelength_number",
    "rms_spot_radius_um",
    "geo_spot_radius_um",
    "relative_throughput",
    "estimated_spectral_fwhm_cm",
    "estimated_snr",
    "estimated_wavelength_shift_cm",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Zemax optical metrics via ZOS-API (Windows only)")
    parser.add_argument(
        "--config",
        type=str,
        default="example_config.json",
        help="Path to JSON config file",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    required = [
        "opticstudio_install_dir",
        "zemax_file_path",
        "output_csv",
        "defocus_values_mm",
        "field_number",
        "wavelength_number",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")

    return config


def ensure_windows() -> None:
    if os.name != "nt":
        raise EnvironmentError(
            "This script is Windows-only. Run it on a Windows machine with licensed OpticStudio + ZOS-API."
        )


def load_zosapi(config: dict[str, Any]) -> tuple[Any, Any]:
    try:
        import clr  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "pythonnet is unavailable. Install it with `pip install pythonnet` in your Windows environment."
        ) from exc

    install_dir = Path(config["opticstudio_install_dir"])
    if not install_dir.exists():
        raise FileNotFoundError(f"OpticStudio install directory not found: {install_dir}")

    net_helper_candidates = [
        install_dir / "ZOS-API" / "ZOSAPI_NetHelper.dll",
        install_dir / "ZOS-API" / "Libraries" / "ZOSAPI_NetHelper.dll",
        install_dir / "ZOSAPI_NetHelper.dll",
    ]

    zosapi_candidates = [
        install_dir / "ZOS-API" / "ZOSAPI.dll",
        install_dir / "ZOS-API" / "Libraries" / "ZOSAPI.dll",
        install_dir / "ZOSAPI.dll",
    ]

    net_helper_path = next((path for path in net_helper_candidates if path.exists()), None)
    zosapi_path = next((path for path in zosapi_candidates if path.exists()), None)

    if net_helper_path is None or zosapi_path is None:
        raise FileNotFoundError(
            "Could not locate ZOS-API DLLs. Verify opticstudio_install_dir and check ZOS-API installation."
        )

    # ZOS-API binding is version-dependent; keep this explicit.
    clr.AddReference(str(net_helper_path))
    clr.AddReference(str(zosapi_path))

    try:
        import ZOSAPI  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Failed to import ZOSAPI after adding references. "
            "Check OpticStudio version, install path, and Python/.NET compatibility."
        ) from exc

    return clr, ZOSAPI


def connect_opticstudio(ZOSAPI: Any) -> tuple[Any, Any]:
    try:
        connection = ZOSAPI.ZOSAPI_Connection()
        application = connection.CreateNewApplication()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Could not create OpticStudio standalone application. "
            "Check license availability and API permissions."
        ) from exc

    if application is None:
        raise RuntimeError("ZOS-API returned null application handle")

    try:
        if not application.IsValidLicenseForAPI:
            raise RuntimeError("OpticStudio license is not valid for API access")
    except Exception:
        # Property name can vary slightly across versions; continue and rely on subsequent failures if unsupported.
        pass

    system = application.PrimarySystem
    if system is None:
        raise RuntimeError("Failed to access PrimarySystem from OpticStudio application")

    return application, system


def load_model(system: Any, zemax_file_path: Path) -> None:
    if not zemax_file_path.exists():
        raise FileNotFoundError(f"Zemax model file not found: {zemax_file_path}")

    try:
        # The second argument (save_if_needed) is version/model dependent; False is a safe default.
        system.LoadFile(str(zemax_file_path), False)
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Failed to load Zemax model file via ZOS-API. "
            "Verify file path and model compatibility with installed OpticStudio version."
        ) from exc


def apply_defocus_mm(system: Any, defocus_mm: float) -> None:
    """
    Apply defocus perturbation.

    TODO (model-specific):
    - Replace this placeholder with the exact defocus mechanism for your lens model,
      e.g., image surface shift, compensator update, or dedicated tolerance operand.
    - Confirm units and sign conventions in your model.
    """
    lde = getattr(system, "LDE", None)
    if lde is None:
        raise RuntimeError("System does not expose LDE. Cannot apply defocus perturbation.")

    try:
        image_surface = lde.GetSurfaceAt(lde.NumberOfSurfaces - 1)
        image_surface.Thickness = float(defocus_mm)
    except Exception as exc:
        raise RuntimeError(
            "Defocus application failed. Update apply_defocus_mm() for your OpticStudio model structure."
        ) from exc


def extract_spot_metrics(system: Any, field_number: int, wavelength_number: int) -> tuple[float, float]:
    """
    Extract RMS and geometric spot radius (um) from analysis.

    TODO (version-dependent):
    - The concrete analysis class/settings calls can differ by OpticStudio release.
    - Replace analysis setup/result parsing with your validated API sequence.
    """
    analyses = getattr(system, "Analyses", None)
    if analyses is None:
        raise RuntimeError("System does not expose Analyses object.")

    try:
        # Common pattern in many API examples (may require adaptation).
        analysis = analyses.New_StandardSpot()
        settings = analysis.GetSettings()

        if hasattr(settings, "Field") and hasattr(settings.Field, "SetFieldNumber"):
            settings.Field.SetFieldNumber(int(field_number))
        if hasattr(settings, "Wavelength") and hasattr(settings.Wavelength, "SetWavelengthNumber"):
            settings.Wavelength.SetWavelengthNumber(int(wavelength_number))

        analysis.ApplyAndWaitForCompletion()
        results = analysis.GetResults()

        # TODO: verify exact accessor names for your OpticStudio version.
        rms = float(results.GetDataGrid(0).Values[0, 0])
        geo = float(results.GetDataGrid(0).Values[0, 1])

        analysis.Close()
        return rms, geo
    except Exception as exc:
        raise RuntimeError(
            "Spot analysis extraction failed. Update extract_spot_metrics() with version-specific ZOS-API calls."
        ) from exc


def extract_relative_throughput(system: Any, field_number: int, wavelength_number: int) -> float:
    """
    Extract relative throughput (0..1).

    TODO (version/model-dependent):
    - Replace with your validated throughput/irradiance analysis API calls.
    - Ensure normalization convention (reference configuration == 1.0).
    """
    analyses = getattr(system, "Analyses", None)
    if analyses is None:
        raise RuntimeError("System does not expose Analyses object.")

    try:
        analysis = analyses.New_StandardImageSimulation()
        settings = analysis.GetSettings()

        if hasattr(settings, "Field") and hasattr(settings.Field, "SetFieldNumber"):
            settings.Field.SetFieldNumber(int(field_number))
        if hasattr(settings, "Wavelength") and hasattr(settings.Wavelength, "SetWavelengthNumber"):
            settings.Wavelength.SetWavelengthNumber(int(wavelength_number))

        analysis.ApplyAndWaitForCompletion()
        results = analysis.GetResults()

        # TODO: confirm the metric accessor for your chosen throughput analysis.
        throughput = float(results.GetDataGrid(0).Values[0, 0])
        analysis.Close()

        if not np.isfinite(throughput):
            raise RuntimeError("Non-finite throughput value returned by analysis")

        return max(0.0, min(1.0, throughput))
    except Exception as exc:
        raise RuntimeError(
            "Throughput extraction failed. Update extract_relative_throughput() for your model/analysis workflow."
        ) from exc


def map_optical_to_raman(
    rms_spot_radius_um: float,
    geo_spot_radius_um: float,
    relative_throughput: float,
    defocus_mm: float,
) -> tuple[float, float, float]:
    """
    Convert optical metrics into Raman-degradation parameters.

    Heuristic mappings (documented approximations):
    - estimated_spectral_fwhm_cm = 0.18 * RMS_spot + 0.04 * GEO_spot
    - estimated_snr = 40 * relative_throughput
    - estimated_wavelength_shift_cm = 0.8 * defocus_mm

    Adjust coefficients based on calibration data when available.
    """
    estimated_spectral_fwhm_cm = 0.18 * float(rms_spot_radius_um) + 0.04 * float(geo_spot_radius_um)
    estimated_snr = 40.0 * float(relative_throughput)
    estimated_wavelength_shift_cm = 0.8 * float(defocus_mm)

    return estimated_spectral_fwhm_cm, estimated_snr, estimated_wavelength_shift_cm


def resolve_output_path(config_path: Path, configured_output: str) -> Path:
    output_path = Path(configured_output)
    if output_path.is_absolute():
        return output_path
    return (config_path.parent / output_path).resolve()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()

    ensure_windows()
    config = load_config(config_path)

    _, ZOSAPI = load_zosapi(config)
    application, system = connect_opticstudio(ZOSAPI)

    output_path = resolve_output_path(config_path, config["output_csv"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    zemax_file_path = Path(config["zemax_file_path"])
    load_model(system, zemax_file_path)

    field_number = int(config["field_number"])
    wavelength_number = int(config["wavelength_number"])
    defocus_values = [float(v) for v in config["defocus_values_mm"]]

    rows: list[dict[str, Any]] = []

    try:
        for index, defocus_mm in enumerate(defocus_values, start=1):
            apply_defocus_mm(system, defocus_mm)

            rms_spot_radius_um, geo_spot_radius_um = extract_spot_metrics(
                system,
                field_number,
                wavelength_number,
            )
            relative_throughput = extract_relative_throughput(
                system,
                field_number,
                wavelength_number,
            )

            estimated_fwhm, estimated_snr, estimated_shift = map_optical_to_raman(
                rms_spot_radius_um,
                geo_spot_radius_um,
                relative_throughput,
                defocus_mm,
            )

            rows.append(
                {
                    "configuration_id": f"CFG_{index:03d}",
                    "zemax_file": str(zemax_file_path),
                    "defocus_mm": defocus_mm,
                    "field_number": field_number,
                    "wavelength_number": wavelength_number,
                    "rms_spot_radius_um": rms_spot_radius_um,
                    "geo_spot_radius_um": geo_spot_radius_um,
                    "relative_throughput": relative_throughput,
                    "estimated_spectral_fwhm_cm": estimated_fwhm,
                    "estimated_snr": estimated_snr,
                    "estimated_wavelength_shift_cm": estimated_shift,
                    "notes": "exported via ZOS-API",
                }
            )

        if not rows:
            raise RuntimeError("No rows were generated. Check configuration and model setup.")

        df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
        df.to_csv(output_path, index=False, float_format="%.6f")

        print(f"Saved Zemax metrics: {output_path}")
        print(f"Rows written: {len(df)}")
    finally:
        try:
            application.CloseApplication()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ZOS-API export failed.")
        print(str(exc))
        print(
            "\nSetup checklist:\n"
            "1. Run on Windows.\n"
            "2. Confirm OpticStudio is licensed and installed.\n"
            "3. Verify pythonnet compatibility with installed OpticStudio/.NET runtime.\n"
            "4. Update TODO sections in export_zemax_metrics.py for your OpticStudio version/model."  # noqa: E501
        )
        sys.exit(1)
