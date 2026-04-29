#include "Spectrum.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace raman {

Spectrum::Spectrum(
    std::vector<double> intensity_values,
    std::vector<double> axis_values,
    int label,
    std::string label_text,
    std::string sample_text
)
    : intensity(std::move(intensity_values)),
      spectral_axis(std::move(axis_values)),
      label_id(label),
      label_name(std::move(label_text)),
      sample_id(std::move(sample_text)) {
}

std::size_t Spectrum::size() const noexcept {
    return intensity.size();
}

double Spectrum::mean() const {
    if (intensity.empty()) {
        return 0.0;
    }

    const double sum = std::accumulate(intensity.begin(), intensity.end(), 0.0);
    return sum / static_cast<double>(intensity.size());
}

double Spectrum::max() const {
    if (intensity.empty()) {
        return 0.0;
    }

    return *std::max_element(intensity.begin(), intensity.end());
}

double Spectrum::min() const {
    if (intensity.empty()) {
        return 0.0;
    }

    return *std::min_element(intensity.begin(), intensity.end());
}

void Spectrum::normalize_min_max() {
    if (intensity.empty()) {
        return;
    }

    const double min_value = min();
    const double max_value = max();
    const double range = max_value - min_value;

    if (range == 0.0) {
        return;
    }

    for (double& value : intensity) {
        value = (value - min_value) / range;
    }
}

void Spectrum::normalize_l2() {
    if (intensity.empty()) {
        return;
    }

    double squared_sum = 0.0;
    for (const double value : intensity) {
        squared_sum += value * value;
    }

    const double l2_norm = std::sqrt(squared_sum);
    if (l2_norm == 0.0) {
        return;
    }

    for (double& value : intensity) {
        value /= l2_norm;
    }
}

void Spectrum::print_summary() const {
    std::cout << "Spectrum summary\n";
    std::cout << "  sample_id: " << sample_id << "\n";
    std::cout << "  label_id: " << label_id << "\n";
    std::cout << "  label_name: " << label_name << "\n";
    std::cout << "  points: " << size() << "\n";
    std::cout << "  min intensity: " << min() << "\n";
    std::cout << "  max intensity: " << max() << "\n";
    std::cout << "  mean intensity: " << mean() << "\n";
}

} // namespace raman
