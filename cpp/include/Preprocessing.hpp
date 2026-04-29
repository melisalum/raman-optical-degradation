#pragma once

#include <vector>

#include "Spectrum.hpp"

namespace raman {

class Preprocessing {
public:
    static void mean_center(Spectrum& spectrum);
    static void vector_normalize(Spectrum& spectrum);
    static void min_max_normalize(Spectrum& spectrum);

    static void savitzky_golay_smooth(
        Spectrum& spectrum,
        int window_size,
        int polynomial_order
    );

    static void preprocess_dataset(std::vector<Spectrum>& spectra);
};

} // namespace raman
