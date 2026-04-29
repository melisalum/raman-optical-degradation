// Windows-only ZOS-API C++ template for OpticStudio metric export.
//
// Recommended environment:
// - Windows 10/11
// - Visual Studio (matching toolset for your OpticStudio/ZOS-API version)
// - Licensed Ansys Zemax OpticStudio with ZOS-API access
//
// This template is intentionally conservative and includes guarded TODO sections
// because exact ZOS-API C++ call patterns can vary by OpticStudio version.

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct ZemaxRow {
    std::string configuration_id;
    std::string zemax_file;
    double defocus_mm;
    int field_number;
    int wavelength_number;
    double rms_spot_radius_um;
    double geo_spot_radius_um;
    double relative_throughput;
    double estimated_spectral_fwhm_cm;
    double estimated_snr;
    double estimated_wavelength_shift_cm;
    std::string notes;
};

static void write_csv(const std::string& output_csv, const std::vector<ZemaxRow>& rows) {
    std::ofstream out(output_csv);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open output CSV: " + output_csv);
    }

    out << "configuration_id,zemax_file,defocus_mm,field_number,wavelength_number,"
        << "rms_spot_radius_um,geo_spot_radius_um,relative_throughput,"
        << "estimated_spectral_fwhm_cm,estimated_snr,estimated_wavelength_shift_cm,notes\n";

    out << std::fixed << std::setprecision(6);
    for (const auto& row : rows) {
        out << row.configuration_id << ","
            << row.zemax_file << ","
            << row.defocus_mm << ","
            << row.field_number << ","
            << row.wavelength_number << ","
            << row.rms_spot_radius_um << ","
            << row.geo_spot_radius_um << ","
            << row.relative_throughput << ","
            << row.estimated_spectral_fwhm_cm << ","
            << row.estimated_snr << ","
            << row.estimated_wavelength_shift_cm << ","
            << row.notes << "\n";
    }
}

int main() {
    try {
        // TODO: Set these Windows paths for your environment.
        const std::string opticstudio_install_dir =
            "C:/Program Files/Ansys Zemax OpticStudio 2026 R1.00";
        const std::string zosapi_nethelper_dll =
            opticstudio_install_dir + "/ZOS-API/ZOSAPI_NetHelper.dll";
        const std::string zosapi_dll =
            opticstudio_install_dir + "/ZOS-API/ZOSAPI.dll";

        const std::string zemax_file_path =
            "C:/path/to/model.zos";
        const std::string output_csv_path =
            "../exported_metrics/zemax_optical_metrics.csv";

        const std::vector<double> defocus_values_mm = {-1.0, -0.5, 0.0, 0.5, 1.0};
        const int field_number = 1;
        const int wavelength_number = 1;

        // TODO: Initialize CLR / .NET hosting and load ZOSAPI assemblies.
        // TODO: Create standalone ZOS-API connection and application handle.
        // TODO: Open model (zemax_file_path) in PrimarySystem.

        std::vector<ZemaxRow> rows;
        rows.reserve(defocus_values_mm.size());

        for (std::size_t i = 0; i < defocus_values_mm.size(); ++i) {
            const double defocus_mm = defocus_values_mm[i];

            // TODO: Apply defocus perturbation for your specific model configuration.
            // Example approaches:
            // - image surface thickness perturbation
            // - compensator parameter update
            // - tolerance operand workflow

            // TODO: Run spot/geometry analysis and extract real values.
            // Placeholder variables below MUST be replaced with actual analysis outputs.
            double rms_spot_radius_um = 0.0;
            double geo_spot_radius_um = 0.0;
            double relative_throughput = 0.0;

            // TODO: Replace this guard with real extracted metrics.
            if (rms_spot_radius_um <= 0.0 || geo_spot_radius_um <= 0.0 || relative_throughput <= 0.0) {
                throw std::runtime_error(
                    "Spot/throughput metrics are not extracted. "
                    "Implement version-specific ZOS-API analysis calls in Program.cpp."
                );
            }

            // Heuristic Raman mapping coefficients (tunable via calibration).
            const double estimated_spectral_fwhm_cm =
                0.18 * rms_spot_radius_um + 0.04 * geo_spot_radius_um;
            const double estimated_snr = 40.0 * relative_throughput;
            const double estimated_wavelength_shift_cm = 0.8 * defocus_mm;

            rows.push_back(
                ZemaxRow{
                    "CFG_" + std::to_string(static_cast<int>(i) + 1),
                    zemax_file_path,
                    defocus_mm,
                    field_number,
                    wavelength_number,
                    rms_spot_radius_um,
                    geo_spot_radius_um,
                    relative_throughput,
                    estimated_spectral_fwhm_cm,
                    estimated_snr,
                    estimated_wavelength_shift_cm,
                    "exported via ZOS-API"
                }
            );
        }

        write_csv(output_csv_path, rows);

        // TODO: Close OpticStudio application and release resources.

        std::cout << "Saved Zemax metrics to: " << output_csv_path << std::endl;
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ZOS-API template execution failed: " << ex.what() << std::endl;
        std::cerr << "This template requires Windows + licensed OpticStudio + version-specific API wiring." << std::endl;
        return 1;
    }
}
