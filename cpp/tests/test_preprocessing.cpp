#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "Preprocessing.hpp"
#include "Spectrum.hpp"

int main() {
    raman::Spectrum spectrum(
        std::vector<double>{1.0, 2.0, 3.0, 4.0, 5.0},
        std::vector<double>{100.0, 101.0, 102.0, 103.0, 104.0},
        0,
        "Class 0",
        "sample_0"
    );

    raman::Preprocessing::savitzky_golay_smooth(spectrum, 5, 2);
    assert(spectrum.intensity.size() == 5);

    raman::Preprocessing::vector_normalize(spectrum);
    double norm_sq = 0.0;
    for (const double value : spectrum.intensity) {
        norm_sq += value * value;
    }

    const double norm = std::sqrt(norm_sq);
    assert(std::abs(norm - 1.0) < 1e-9);

    raman::Preprocessing::min_max_normalize(spectrum);
    double min_value = spectrum.intensity.front();
    double max_value = spectrum.intensity.front();
    for (const double value : spectrum.intensity) {
        if (value < min_value) {
            min_value = value;
        }
        if (value > max_value) {
            max_value = value;
        }
    }

    assert(min_value >= -1e-12);
    assert(max_value <= 1.0 + 1e-12);

    std::cout << "test_preprocessing passed\n";
    return 0;
}
