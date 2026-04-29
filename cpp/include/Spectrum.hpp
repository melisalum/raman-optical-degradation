#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace raman {

class Spectrum {
public:
    std::vector<double> intensity;
    std::vector<double> spectral_axis;
    int label_id = -1;
    std::string label_name;
    std::string sample_id;

    Spectrum() = default;
    Spectrum(
        std::vector<double> intensity_values,
        std::vector<double> axis_values,
        int label,
        std::string label_text,
        std::string sample_text
    );

    std::size_t size() const noexcept;
    double mean() const;
    double max() const;
    double min() const;

    void normalize_min_max();
    void normalize_l2();

    void print_summary() const;
};

} // namespace raman
