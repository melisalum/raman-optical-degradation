#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "CsvLoader.hpp"

int main() {
    namespace fs = std::filesystem;

    const fs::path temp_dir = fs::temp_directory_path() / "raman_cpp_test_csv_loader";
    fs::create_directories(temp_dir);

    const fs::path spectra_path = temp_dir / "spectra.csv";
    const fs::path labels_path = temp_dir / "labels.csv";
    const fs::path axis_path = temp_dir / "axis.csv";

    {
        std::ofstream spectra_file(spectra_path);
        spectra_file << "feature_0000,feature_0001,feature_0002\n";
        spectra_file << "1.0,2.0,3.0\n";
        spectra_file << "4.0,5.0,6.0\n";
    }

    {
        std::ofstream labels_file(labels_path);
        labels_file << "sample_id,label_id\n";
        labels_file << "sample_000001,0\n";
        labels_file << "sample_000002,1\n";
    }

    {
        std::ofstream axis_file(axis_path);
        axis_file << "feature_index,spectral_axis\n";
        axis_file << "0,500\n";
        axis_file << "1,501\n";
        axis_file << "2,502\n";
    }

    const auto spectra = raman::CsvLoader::load_spectra_csv(spectra_path.string());
    const auto labels = raman::CsvLoader::load_labels_csv(labels_path.string());
    const auto axis = raman::CsvLoader::load_spectral_axis_csv(axis_path.string());
    const auto objects = raman::CsvLoader::build_spectra(spectra, labels, axis);

    assert(spectra.size() == 2);
    assert(spectra[0].size() == 3);
    assert(labels.size() == 2);
    assert(axis.size() == 3);
    assert(objects.size() == 2);
    assert(objects[0].intensity[0] == 1.0);
    assert(objects[1].label_id == 1);
    assert(objects[0].spectral_axis[2] == 502.0);

    std::cout << "test_csv_loader passed\n";
    return 0;
}
