#include "Preprocessing.hpp"

#include <cmath>
#include <numeric>
#include <stdexcept>

namespace raman {

void Preprocessing::mean_center(Spectrum& spectrum) {
    if (spectrum.intensity.empty()) {
        return;
    }

    const double mu = spectrum.mean();
    for (double& value : spectrum.intensity) {
        value -= mu;
    }
}

void Preprocessing::vector_normalize(Spectrum& spectrum) {
    spectrum.normalize_l2();
}

void Preprocessing::min_max_normalize(Spectrum& spectrum) {
    spectrum.normalize_min_max();
}

void Preprocessing::savitzky_golay_smooth(
    Spectrum& spectrum,
    int window_size,
    int polynomial_order
) {
    if (spectrum.intensity.empty()) {
        return;
    }

    if (window_size < 3 || window_size % 2 == 0) {
        throw std::invalid_argument("Smoothing window must be odd and >= 3");
    }

    if (polynomial_order < 0) {
        throw std::invalid_argument("Polynomial order must be non-negative");
    }

    // TODO: Replace moving-average fallback with full Savitzky-Golay coefficients.
    // This preserves spectral trends and length while staying dependency-free.
    (void)polynomial_order;
    const int half_window = window_size / 2;
    const std::size_t n = spectrum.intensity.size();

    std::vector<double> smoothed(n, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        const int left = static_cast<int>(i) - half_window;
        const int right = static_cast<int>(i) + half_window;

        double accumulator = 0.0;
        int count = 0;

        for (int j = left; j <= right; ++j) {
            if (j < 0 || j >= static_cast<int>(n)) {
                continue;
            }
            accumulator += spectrum.intensity[static_cast<std::size_t>(j)];
            ++count;
        }

        smoothed[i] = (count > 0) ? (accumulator / static_cast<double>(count)) : spectrum.intensity[i];
    }

    spectrum.intensity = std::move(smoothed);
}

void Preprocessing::preprocess_dataset(std::vector<Spectrum>& spectra) {
    for (Spectrum& spectrum : spectra) {
        savitzky_golay_smooth(spectrum, 5, 2);
        vector_normalize(spectrum);
    }
}

} // namespace raman
