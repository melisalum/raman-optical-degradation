#include "Metrics.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace raman {

DatasetSummary Metrics::summarize(const std::vector<Spectrum>& spectra) {
    if (spectra.empty()) {
        throw std::runtime_error("Cannot summarize empty spectra dataset");
    }

    DatasetSummary summary;
    summary.number_of_spectra = spectra.size();
    summary.number_of_features = spectra.front().size();
    summary.global_min_intensity = std::numeric_limits<double>::infinity();
    summary.global_max_intensity = -std::numeric_limits<double>::infinity();
    summary.mean_spectrum.assign(summary.number_of_features, 0.0);

    for (const Spectrum& spectrum : spectra) {
        if (spectrum.size() != summary.number_of_features) {
            throw std::runtime_error("Inconsistent feature count while computing dataset summary");
        }

        summary.class_counts[spectrum.label_id] += 1;

        for (std::size_t i = 0; i < summary.number_of_features; ++i) {
            const double value = spectrum.intensity[i];
            if (value < summary.global_min_intensity) {
                summary.global_min_intensity = value;
            }
            if (value > summary.global_max_intensity) {
                summary.global_max_intensity = value;
            }
            summary.mean_spectrum[i] += value;
        }
    }

    for (double& value : summary.mean_spectrum) {
        value /= static_cast<double>(summary.number_of_spectra);
    }

    summary.number_of_classes = summary.class_counts.size();
    return summary;
}

void Metrics::save_dataset_summary(const DatasetSummary& summary, const std::string& path) {
    std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not write dataset summary to: " + path);
    }

    output << "Raman Dataset Summary\n";
    output << "number_of_spectra: " << summary.number_of_spectra << "\n";
    output << "number_of_features: " << summary.number_of_features << "\n";
    output << "number_of_classes: " << summary.number_of_classes << "\n";
    output << "global_min_intensity: " << summary.global_min_intensity << "\n";
    output << "global_max_intensity: " << summary.global_max_intensity << "\n";
    output << "class_counts: " << class_counts_to_string(summary.class_counts) << "\n";
}

void Metrics::save_mean_spectrum_csv(
    const DatasetSummary& summary,
    const std::vector<double>& spectral_axis,
    const std::string& path
) {
    std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not write mean spectrum CSV to: " + path);
    }

    std::vector<double> axis = spectral_axis;
    if (axis.size() != summary.mean_spectrum.size()) {
        axis.resize(summary.mean_spectrum.size());
        for (std::size_t i = 0; i < axis.size(); ++i) {
            axis[i] = static_cast<double>(i);
        }
    }

    output << "spectral_axis,mean_intensity\n";
    output << std::fixed << std::setprecision(10);

    for (std::size_t i = 0; i < summary.mean_spectrum.size(); ++i) {
        output << axis[i] << "," << summary.mean_spectrum[i] << "\n";
    }
}

std::string Metrics::class_counts_to_string(const std::map<int, std::size_t>& counts) {
    std::ostringstream stream;
    bool first = true;

    for (const auto& [class_id, count] : counts) {
        if (!first) {
            stream << ", ";
        }
        stream << class_id << ":" << count;
        first = false;
    }

    return stream.str();
}

} // namespace raman
