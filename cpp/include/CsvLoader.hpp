#pragma once

#include <string>
#include <vector>

#include "Spectrum.hpp"

namespace raman {

class CsvLoader {
public:
    static std::vector<std::vector<double>> load_spectra_csv(const std::string& path);
    static std::vector<int> load_labels_csv(const std::string& path);
    static std::vector<double> load_spectral_axis_csv(const std::string& path);

    static std::vector<Spectrum> build_spectra(
        const std::vector<std::vector<double>>& spectra,
        const std::vector<int>& labels,
        const std::vector<double>& spectral_axis
    );

    static void save_spectra_csv(const std::vector<Spectrum>& spectra, const std::string& path);
};

} // namespace raman
