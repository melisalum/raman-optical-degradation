#include "OpticalDegradation.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace raman {
namespace {

bool is_axis_ascending(const std::vector<double>& axis) {
    if (axis.size() < 2) {
        return true;
    }
    return axis.front() <= axis.back();
}

double mean_axis_spacing(const std::vector<double>& axis) {
    if (axis.size() < 2) {
        return 1.0;
    }

    double total_spacing = 0.0;
    std::size_t count = 0;

    for (std::size_t i = 1; i < axis.size(); ++i) {
        const double spacing = std::abs(axis[i] - axis[i - 1]);
        if (spacing > 0.0) {
            total_spacing += spacing;
            ++count;
        }
    }

    if (count == 0) {
        return 1.0;
    }

    return total_spacing / static_cast<double>(count);
}

double linear_interpolate_with_edge_fill(
    const std::vector<double>& axis,
    const std::vector<double>& intensity,
    double query
) {
    if (axis.empty() || intensity.empty()) {
        return 0.0;
    }

    if (axis.size() != intensity.size()) {
        throw std::runtime_error("Axis/intensity size mismatch during interpolation");
    }

    if (axis.size() == 1) {
        return intensity.front();
    }

    const bool ascending = is_axis_ascending(axis);

    if (ascending) {
        if (query <= axis.front()) {
            return intensity.front();
        }
        if (query >= axis.back()) {
            return intensity.back();
        }

        const auto upper = std::lower_bound(axis.begin(), axis.end(), query);
        const std::size_t upper_idx = static_cast<std::size_t>(std::distance(axis.begin(), upper));
        const std::size_t lower_idx = upper_idx - 1;

        const double x0 = axis[lower_idx];
        const double x1 = axis[upper_idx];
        const double y0 = intensity[lower_idx];
        const double y1 = intensity[upper_idx];

        if (x1 == x0) {
            return y0;
        }

        const double t = (query - x0) / (x1 - x0);
        return y0 + t * (y1 - y0);
    }

    if (query >= axis.front()) {
        return intensity.front();
    }
    if (query <= axis.back()) {
        return intensity.back();
    }

    const auto upper = std::lower_bound(axis.begin(), axis.end(), query, std::greater<double>());
    const std::size_t upper_idx = static_cast<std::size_t>(std::distance(axis.begin(), upper));
    const std::size_t lower_idx = upper_idx - 1;

    const double x0 = axis[lower_idx];
    const double x1 = axis[upper_idx];
    const double y0 = intensity[lower_idx];
    const double y1 = intensity[upper_idx];

    if (x1 == x0) {
        return y0;
    }

    const double t = (query - x0) / (x1 - x0);
    return y0 + t * (y1 - y0);
}

} // namespace

void OpticalDegradation::add_gaussian_noise(Spectrum& spectrum, double snr, unsigned int seed) {
    if (spectrum.intensity.empty()) {
        return;
    }

    if (snr <= 0.0) {
        throw std::invalid_argument("SNR must be > 0 for Gaussian noise simulation");
    }

    double squared_sum = 0.0;
    for (const double value : spectrum.intensity) {
        squared_sum += value * value;
    }

    const double signal_rms = std::sqrt(squared_sum / static_cast<double>(spectrum.intensity.size()));
    const double noise_std = signal_rms / snr;

    std::mt19937 generator(seed);
    std::normal_distribution<double> gaussian(0.0, noise_std);

    for (double& value : spectrum.intensity) {
        value += gaussian(generator);
    }
}

void OpticalDegradation::apply_gaussian_broadening(Spectrum& spectrum, double fwhm_cm) {
    if (spectrum.intensity.empty()) {
        return;
    }

    if (fwhm_cm <= 0.0) {
        throw std::invalid_argument("FWHM must be > 0 for broadening simulation");
    }

    const double sigma_cm = fwhm_cm / 2.355;
    if (sigma_cm <= 0.0) {
        return;
    }

    const std::size_t n = spectrum.intensity.size();

    const bool has_axis = spectrum.spectral_axis.size() == n;
    const std::vector<double> axis = has_axis ? spectrum.spectral_axis : std::vector<double>{};

    const double spacing = has_axis ? mean_axis_spacing(axis) : 1.0;
    const double sigma_points = sigma_cm / spacing;
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma_points)));

    std::vector<double> blurred(n, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        double weighted_sum = 0.0;
        double weight_sum = 0.0;

        const int left = static_cast<int>(i) - radius;
        const int right = static_cast<int>(i) + radius;

        for (int j = left; j <= right; ++j) {
            if (j < 0 || j >= static_cast<int>(n)) {
                continue;
            }

            double delta_cm = 0.0;
            if (has_axis) {
                delta_cm = std::abs(axis[static_cast<std::size_t>(j)] - axis[i]);
            } else {
                delta_cm = std::abs(static_cast<double>(j) - static_cast<double>(i));
            }

            const double exponent = -0.5 * (delta_cm / sigma_cm) * (delta_cm / sigma_cm);
            const double weight = std::exp(exponent);

            weighted_sum += weight * spectrum.intensity[static_cast<std::size_t>(j)];
            weight_sum += weight;
        }

        blurred[i] = (weight_sum > 0.0) ? (weighted_sum / weight_sum) : spectrum.intensity[i];
    }

    spectrum.intensity = std::move(blurred);
}

void OpticalDegradation::apply_wavelength_shift(Spectrum& spectrum, double shift_cm) {
    if (spectrum.intensity.empty() || shift_cm == 0.0) {
        return;
    }

    const std::size_t n = spectrum.intensity.size();

    std::vector<double> axis = spectrum.spectral_axis;
    if (axis.size() != n) {
        axis.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            axis[i] = static_cast<double>(i);
        }
    }

    const std::vector<double> original = spectrum.intensity;
    std::vector<double> shifted(n, 0.0);

    // Positive shift moves peaks to higher Raman shift, so sample from x - shift.
    for (std::size_t i = 0; i < n; ++i) {
        const double query = axis[i] - shift_cm;
        shifted[i] = linear_interpolate_with_edge_fill(axis, original, query);
    }

    spectrum.intensity = std::move(shifted);
}

void OpticalDegradation::apply_throughput_loss(Spectrum& spectrum, double throughput_fraction) {
    if (spectrum.intensity.empty()) {
        return;
    }

    if (throughput_fraction < 0.0) {
        throw std::invalid_argument("Throughput fraction must be >= 0");
    }

    for (double& value : spectrum.intensity) {
        value *= throughput_fraction;
    }
}

} // namespace raman
