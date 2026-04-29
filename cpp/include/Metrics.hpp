#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "Spectrum.hpp"

namespace raman {

struct DatasetSummary {
    std::size_t number_of_spectra = 0;
    std::size_t number_of_features = 0;
    std::size_t number_of_classes = 0;
    std::map<int, std::size_t> class_counts;
    double global_min_intensity = 0.0;
    double global_max_intensity = 0.0;
    std::vector<double> mean_spectrum;
};

class Metrics {
public:
    static DatasetSummary summarize(const std::vector<Spectrum>& spectra);

    static void save_dataset_summary(const DatasetSummary& summary, const std::string& path);

    static void save_mean_spectrum_csv(
        const DatasetSummary& summary,
        const std::vector<double>& spectral_axis,
        const std::string& path
    );

    static std::string class_counts_to_string(const std::map<int, std::size_t>& counts);
};

} // namespace raman
