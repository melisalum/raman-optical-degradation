#include "CsvLoader.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace raman {
namespace {

std::string trim(const std::string& input) {
    std::size_t start = 0;
    while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start])) != 0) {
        ++start;
    }

    std::size_t end = input.size();
    while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1])) != 0) {
        --end;
    }

    return input.substr(start, end - start);
}

std::string to_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> tokens;
    std::string current;
    bool in_quotes = false;

    for (const char ch : line) {
        if (ch == '"') {
            in_quotes = !in_quotes;
            continue;
        }

        if (ch == ',' && !in_quotes) {
            tokens.push_back(trim(current));
            current.clear();
            continue;
        }

        current.push_back(ch);
    }

    tokens.push_back(trim(current));
    return tokens;
}

bool try_parse_double(const std::string& token, double& value) {
    const std::string cleaned = trim(token);
    if (cleaned.empty()) {
        return false;
    }

    try {
        std::size_t parsed_characters = 0;
        value = std::stod(cleaned, &parsed_characters);
        return parsed_characters == cleaned.size();
    } catch (...) {
        return false;
    }
}

bool try_parse_int(const std::string& token, int& value) {
    const std::string cleaned = trim(token);
    if (cleaned.empty()) {
        return false;
    }

    try {
        std::size_t parsed_characters = 0;
        value = std::stoi(cleaned, &parsed_characters);
        return parsed_characters == cleaned.size();
    } catch (...) {
        return false;
    }
}

std::vector<double> default_axis(const std::size_t n_features) {
    std::vector<double> axis(n_features, 0.0);
    for (std::size_t i = 0; i < n_features; ++i) {
        axis[i] = static_cast<double>(i);
    }
    return axis;
}

} // namespace

std::vector<std::vector<double>> CsvLoader::load_spectra_csv(const std::string& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Could not open spectra CSV: " + path);
    }

    std::vector<std::vector<double>> spectra;
    std::string line;
    bool inspected_first_content_row = false;
    std::size_t expected_features = 0;
    std::size_t line_number = 0;

    while (std::getline(input, line)) {
        ++line_number;
        const std::string cleaned_line = trim(line);
        if (cleaned_line.empty()) {
            continue;
        }

        const std::vector<std::string> tokens = split_csv_line(cleaned_line);
        if (tokens.empty()) {
            continue;
        }

        if (!inspected_first_content_row) {
            inspected_first_content_row = true;
            bool header_row = false;
            for (const std::string& token : tokens) {
                double parsed_value = 0.0;
                if (!try_parse_double(token, parsed_value)) {
                    header_row = true;
                    break;
                }
            }
            if (header_row) {
                continue;
            }
        }

        std::vector<double> row;
        row.reserve(tokens.size());

        for (const std::string& token : tokens) {
            if (trim(token).empty()) {
                continue;
            }

            double parsed_value = 0.0;
            if (!try_parse_double(token, parsed_value)) {
                throw std::runtime_error(
                    "Invalid numeric value in spectra CSV at line " +
                    std::to_string(line_number) + ": '" + token + "'"
                );
            }
            row.push_back(parsed_value);
        }

        if (row.empty()) {
            continue;
        }

        if (expected_features == 0) {
            expected_features = row.size();
        } else if (row.size() != expected_features) {
            throw std::runtime_error(
                "Inconsistent number of features at line " + std::to_string(line_number) +
                ". Expected " + std::to_string(expected_features) +
                " but found " + std::to_string(row.size())
            );
        }

        spectra.push_back(std::move(row));
    }

    if (spectra.empty()) {
        throw std::runtime_error("No spectra rows found in CSV: " + path);
    }

    return spectra;
}

std::vector<int> CsvLoader::load_labels_csv(const std::string& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Could not open labels CSV: " + path);
    }

    std::vector<int> labels;
    std::string line;
    bool inspected_first_content_row = false;
    std::size_t label_column_index = 1;
    std::size_t line_number = 0;

    while (std::getline(input, line)) {
        ++line_number;
        const std::string cleaned_line = trim(line);
        if (cleaned_line.empty()) {
            continue;
        }

        const std::vector<std::string> tokens = split_csv_line(cleaned_line);
        if (tokens.empty()) {
            continue;
        }

        if (!inspected_first_content_row) {
            inspected_first_content_row = true;
            bool header_row = false;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                const std::string lowered = to_lower(trim(tokens[i]));
                if (lowered == "label_id" || lowered == "label" || lowered == "class_id") {
                    label_column_index = i;
                    header_row = true;
                }
            }

            if (header_row) {
                continue;
            }
        }

        if (tokens.size() == 1) {
            label_column_index = 0;
        }

        if (label_column_index >= tokens.size()) {
            throw std::runtime_error(
                "Label column index out of range at line " + std::to_string(line_number)
            );
        }

        int label_value = 0;
        if (!try_parse_int(tokens[label_column_index], label_value)) {
            throw std::runtime_error(
                "Invalid label value at line " + std::to_string(line_number) +
                ": '" + tokens[label_column_index] + "'"
            );
        }

        labels.push_back(label_value);
    }

    if (labels.empty()) {
        throw std::runtime_error("No label rows found in CSV: " + path);
    }

    return labels;
}

std::vector<double> CsvLoader::load_spectral_axis_csv(const std::string& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Could not open spectral axis CSV: " + path);
    }

    std::vector<std::vector<double>> numeric_rows;
    std::string line;
    std::size_t line_number = 0;

    while (std::getline(input, line)) {
        ++line_number;
        const std::string cleaned_line = trim(line);
        if (cleaned_line.empty()) {
            continue;
        }

        const std::vector<std::string> tokens = split_csv_line(cleaned_line);
        if (tokens.empty()) {
            continue;
        }

        std::vector<double> parsed_values;
        parsed_values.reserve(tokens.size());

        bool all_numeric = true;
        for (const std::string& token : tokens) {
            if (trim(token).empty()) {
                continue;
            }

            double value = 0.0;
            if (!try_parse_double(token, value)) {
                all_numeric = false;
                break;
            }
            parsed_values.push_back(value);
        }

        if (!all_numeric) {
            continue;
        }

        if (!parsed_values.empty()) {
            numeric_rows.push_back(std::move(parsed_values));
        }
    }

    if (numeric_rows.empty()) {
        throw std::runtime_error("No numeric spectral axis values found in CSV: " + path);
    }

    if (numeric_rows.size() == 1) {
        return numeric_rows.front();
    }

    bool single_column = true;
    for (const std::vector<double>& row : numeric_rows) {
        if (row.size() != 1) {
            single_column = false;
            break;
        }
    }

    if (single_column) {
        std::vector<double> axis;
        axis.reserve(numeric_rows.size());
        for (const std::vector<double>& row : numeric_rows) {
            axis.push_back(row.front());
        }
        return axis;
    }

    bool first_column_is_index = true;
    for (std::size_t i = 0; i < numeric_rows.size(); ++i) {
        if (numeric_rows[i].size() < 2) {
            first_column_is_index = false;
            break;
        }
        if (std::abs(numeric_rows[i][0] - static_cast<double>(i)) > 1e-6) {
            first_column_is_index = false;
            break;
        }
    }

    std::vector<double> axis;
    axis.reserve(numeric_rows.size());

    if (first_column_is_index) {
        for (const std::vector<double>& row : numeric_rows) {
            axis.push_back(row[1]);
        }
    } else {
        for (const std::vector<double>& row : numeric_rows) {
            axis.push_back(row.back());
        }
    }

    return axis;
}

std::vector<Spectrum> CsvLoader::build_spectra(
    const std::vector<std::vector<double>>& spectra,
    const std::vector<int>& labels,
    const std::vector<double>& spectral_axis
) {
    if (spectra.empty()) {
        throw std::runtime_error("Cannot build spectra objects from empty spectra matrix");
    }

    if (labels.empty()) {
        throw std::runtime_error("Cannot build spectra objects from empty labels vector");
    }

    if (spectra.size() != labels.size()) {
        throw std::runtime_error(
            "Spectra row count and label count do not match: " +
            std::to_string(spectra.size()) + " vs " + std::to_string(labels.size())
        );
    }

    const std::size_t feature_count = spectra.front().size();
    std::vector<double> axis = spectral_axis;
    if (axis.size() != feature_count) {
        axis = default_axis(feature_count);
    }

    std::vector<Spectrum> result;
    result.reserve(spectra.size());

    for (std::size_t i = 0; i < spectra.size(); ++i) {
        if (spectra[i].size() != feature_count) {
            throw std::runtime_error(
                "Inconsistent feature count in spectra row " + std::to_string(i)
            );
        }

        result.emplace_back(
            spectra[i],
            axis,
            labels[i],
            "Class " + std::to_string(labels[i]),
            "sample_" + std::to_string(i)
        );
    }

    return result;
}

void CsvLoader::save_spectra_csv(const std::vector<Spectrum>& spectra, const std::string& path) {
    if (spectra.empty()) {
        throw std::runtime_error("Cannot save spectra CSV from empty dataset");
    }

    const std::size_t feature_count = spectra.front().size();
    std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not open output spectra CSV for writing: " + path);
    }

    for (std::size_t feature = 0; feature < feature_count; ++feature) {
        output << "feature_" << std::setw(4) << std::setfill('0') << feature;
        if (feature + 1 < feature_count) {
            output << ",";
        }
    }
    output << "\n";

    output << std::fixed << std::setprecision(10);
    for (const Spectrum& spectrum : spectra) {
        if (spectrum.size() != feature_count) {
            throw std::runtime_error("Inconsistent feature count while saving spectra CSV");
        }

        for (std::size_t feature = 0; feature < feature_count; ++feature) {
            output << spectrum.intensity[feature];
            if (feature + 1 < feature_count) {
                output << ",";
            }
        }
        output << "\n";
    }
}

} // namespace raman
