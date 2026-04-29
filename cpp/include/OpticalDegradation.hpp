#pragma once

#include "Spectrum.hpp"

namespace raman {

class OpticalDegradation {
public:
    static void add_gaussian_noise(Spectrum& spectrum, double snr, unsigned int seed);

    static void apply_gaussian_broadening(Spectrum& spectrum, double fwhm_cm);

    // Positive shift moves peaks toward higher Raman shift values.
    // Out-of-range interpolation uses nearest-edge fill.
    static void apply_wavelength_shift(Spectrum& spectrum, double shift_cm);

    static void apply_throughput_loss(Spectrum& spectrum, double throughput_fraction);
};

} // namespace raman
