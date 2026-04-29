#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Classifier.hpp"
#include "CsvLoader.hpp"
#include "Evaluation.hpp"
#include "Logger.hpp"
#include "Preprocessing.hpp"

namespace {

struct RuntimeConfig {
    std::size_t train_limit = 6000;
    std::size_t test_limit = 1000;
    bool run_degradation_eval = true;
    std::string classifier_choice = "auto"; // auto | centroid | knn
    int k = 3;
};

struct ManifestEntry {
    std::string degradation_type;
    std::string parameter_name;
    std::string parameter_value;
    std::string output_file;
    std::string physical_interpretation;
};

struct RobustnessResult {
    std::string degradation_type;
    std::string parameter_name;
    std::string parameter_value;
    double accuracy = 0.0;
    double macro_f1 = 0.0;
    double weighted_f1 = 0.0;
    std::size_t number_of_samples = 0;
    std::string output_file;
};

struct ModelEvaluationRow {
    std::string model;
    std::string preprocessing;
    double train_accuracy = 0.0;
    double test_accuracy = 0.0;
    double macro_f1 = 0.0;
    double weighted_f1 = 0.0;

    raman::EvaluationMetrics train_metrics;
    raman::EvaluationMetrics test_metrics;
    std::vector<int> y_train_pred;
    std::vector<int> y_test_pred;
};

struct DataQualityStats {
    std::size_t sample_count = 0;
    std::size_t feature_count = 0;
    std::size_t nan_count = 0;
    std::size_t inf_count = 0;
    std::size_t all_zero_spectra = 0;
    double avg_l2_norm = 0.0;
};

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

bool parse_bool(const std::string& value) {
    const std::string lowered = to_lower(trim(value));
    if (lowered == "true" || lowered == "1" || lowered == "yes" || lowered == "y") {
        return true;
    }
    if (lowered == "false" || lowered == "0" || lowered == "no" || lowered == "n") {
        return false;
    }

    throw std::invalid_argument("Invalid boolean value: " + value + " (use true/false)");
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

RuntimeConfig parse_args(int argc, char* argv[]) {
    RuntimeConfig config;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: ./cpp/build/raman_cpp_pipeline [--train-limit N] [--test-limit N] "
                      << "[--run-degradation-eval true|false] [--classifier auto|centroid|knn] [--k K]\n";
            std::cout << "Defaults: --train-limit 6000 --test-limit 1000 --run-degradation-eval true --classifier auto --k 3\n";
            std::exit(0);
        }

        if (arg == "--train-limit") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --train-limit");
            }
            const long parsed = std::stol(argv[++i]);
            if (parsed <= 0) {
                throw std::invalid_argument("--train-limit must be a positive integer");
            }
            config.train_limit = static_cast<std::size_t>(parsed);
            continue;
        }

        if (arg == "--test-limit") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --test-limit");
            }
            const long parsed = std::stol(argv[++i]);
            if (parsed <= 0) {
                throw std::invalid_argument("--test-limit must be a positive integer");
            }
            config.test_limit = static_cast<std::size_t>(parsed);
            continue;
        }

        if (arg == "--run-degradation-eval") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --run-degradation-eval");
            }
            config.run_degradation_eval = parse_bool(argv[++i]);
            continue;
        }

        if (arg == "--classifier") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --classifier");
            }

            const std::string value = to_lower(argv[++i]);
            if (value != "auto" && value != "centroid" && value != "knn") {
                throw std::invalid_argument("--classifier must be one of: auto, centroid, knn");
            }
            config.classifier_choice = value;
            continue;
        }

        if (arg == "--k") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --k");
            }
            const long parsed = std::stol(argv[++i]);
            if (parsed <= 0) {
                throw std::invalid_argument("--k must be a positive integer");
            }
            config.k = static_cast<int>(parsed);
            continue;
        }

        throw std::invalid_argument("Unknown argument: " + arg);
    }

    return config;
}

std::map<int, std::size_t> class_counts(const std::vector<int>& labels) {
    std::map<int, std::size_t> counts;
    for (const int label : labels) {
        counts[label] += 1;
    }
    return counts;
}

std::string class_counts_to_string(const std::map<int, std::size_t>& counts) {
    std::ostringstream stream;
    bool first = true;
    for (const auto& [label, count] : counts) {
        if (!first) {
            stream << ", ";
        }
        stream << label << ":" << count;
        first = false;
    }
    return stream.str();
}

std::string first_n_labels_to_string(const std::vector<int>& labels, std::size_t n) {
    std::ostringstream stream;
    const std::size_t use_n = std::min(n, labels.size());

    for (std::size_t i = 0; i < use_n; ++i) {
        if (i > 0) {
            stream << ", ";
        }
        stream << labels[i];
    }

    return stream.str();
}

std::vector<std::size_t> select_balanced_indices(const std::vector<int>& labels, std::size_t limit) {
    std::map<int, std::vector<std::size_t>> by_class;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        by_class[labels[i]].push_back(i);
    }

    std::map<int, std::size_t> cursors;
    std::vector<std::size_t> selected;
    selected.reserve(std::min(limit, labels.size()));

    while (selected.size() < limit) {
        bool added_any = false;

        for (auto& [label, indices] : by_class) {
            std::size_t& cursor = cursors[label];
            if (cursor < indices.size() && selected.size() < limit) {
                selected.push_back(indices[cursor]);
                ++cursor;
                added_any = true;
            }
        }

        if (!added_any) {
            break;
        }
    }

    return selected;
}

std::vector<std::vector<double>> gather_spectra(
    const std::vector<std::vector<double>>& source,
    const std::vector<std::size_t>& indices
) {
    std::vector<std::vector<double>> out;
    out.reserve(indices.size());

    for (const std::size_t idx : indices) {
        if (idx >= source.size()) {
            throw std::runtime_error("Spectrum index out of range during subset selection");
        }
        out.push_back(source[idx]);
    }

    return out;
}

std::vector<int> gather_labels(
    const std::vector<int>& source,
    const std::vector<std::size_t>& indices
) {
    std::vector<int> out;
    out.reserve(indices.size());

    for (const std::size_t idx : indices) {
        if (idx >= source.size()) {
            throw std::runtime_error("Label index out of range during subset selection");
        }
        out.push_back(source[idx]);
    }

    return out;
}

DataQualityStats compute_quality_stats(const std::vector<raman::Spectrum>& spectra) {
    DataQualityStats stats;

    if (spectra.empty()) {
        return stats;
    }

    stats.sample_count = spectra.size();
    stats.feature_count = spectra.front().size();

    double norm_sum = 0.0;

    for (const raman::Spectrum& spectrum : spectra) {
        if (spectrum.size() != stats.feature_count) {
            throw std::runtime_error("Inconsistent feature counts while computing data quality stats");
        }

        double squared_sum = 0.0;
        bool has_non_zero = false;

        for (const double value : spectrum.intensity) {
            if (std::isnan(value)) {
                stats.nan_count += 1;
            }
            if (std::isinf(value)) {
                stats.inf_count += 1;
            }
            if (value != 0.0) {
                has_non_zero = true;
            }
            squared_sum += value * value;
        }

        if (!has_non_zero) {
            stats.all_zero_spectra += 1;
        }

        norm_sum += std::sqrt(squared_sum);
    }

    stats.avg_l2_norm = norm_sum / static_cast<double>(stats.sample_count);
    return stats;
}

void write_debug_report(
    const std::filesystem::path& path,
    const std::vector<std::vector<double>>& train_rows,
    const std::vector<int>& train_labels,
    const std::vector<std::vector<double>>& test_rows,
    const std::vector<int>& test_labels,
    const std::vector<raman::Spectrum>& train_raw,
    const std::vector<raman::Spectrum>& train_preprocessed,
    const std::vector<raman::Spectrum>& test_raw,
    const std::vector<raman::Spectrum>& test_preprocessed
) {
    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not write debug report: " + path.string());
    }

    const auto train_counts = class_counts(train_labels);
    const auto test_counts = class_counts(test_labels);

    const DataQualityStats train_raw_stats = compute_quality_stats(train_raw);
    const DataQualityStats train_pre_stats = compute_quality_stats(train_preprocessed);
    const DataQualityStats test_raw_stats = compute_quality_stats(test_raw);
    const DataQualityStats test_pre_stats = compute_quality_stats(test_preprocessed);

    output << "Phase 4 Debug Report\n";
    output << "train spectra count: " << train_rows.size() << "\n";
    output << "train label count: " << train_labels.size() << "\n";
    output << "test spectra count: " << test_rows.size() << "\n";
    output << "test label count: " << test_labels.size() << "\n\n";

    output << "unique train labels: " << train_counts.size() << "\n";
    output << "unique test labels: " << test_counts.size() << "\n";
    output << "train class counts: " << class_counts_to_string(train_counts) << "\n";
    output << "test class counts: " << class_counts_to_string(test_counts) << "\n\n";

    output << "first 10 train labels: " << first_n_labels_to_string(train_labels, 10) << "\n";
    output << "first 10 test labels: " << first_n_labels_to_string(test_labels, 10) << "\n\n";

    output << "feature count train: " << (train_rows.empty() ? 0 : train_rows.front().size()) << "\n";
    output << "feature count test: " << (test_rows.empty() ? 0 : test_rows.front().size()) << "\n\n";

    output << "raw train NaN count: " << train_raw_stats.nan_count << "\n";
    output << "raw train inf count: " << train_raw_stats.inf_count << "\n";
    output << "raw train all-zero spectra: " << train_raw_stats.all_zero_spectra << "\n";
    output << "raw test NaN count: " << test_raw_stats.nan_count << "\n";
    output << "raw test inf count: " << test_raw_stats.inf_count << "\n";
    output << "raw test all-zero spectra: " << test_raw_stats.all_zero_spectra << "\n\n";

    output << std::fixed << std::setprecision(6);
    output << "average L2 norm train before preprocessing: " << train_raw_stats.avg_l2_norm << "\n";
    output << "average L2 norm train after preprocessing: " << train_pre_stats.avg_l2_norm << "\n";
    output << "average L2 norm test before preprocessing: " << test_raw_stats.avg_l2_norm << "\n";
    output << "average L2 norm test after preprocessing: " << test_pre_stats.avg_l2_norm << "\n";
}

ModelEvaluationRow evaluate_centroid_model(
    const std::vector<raman::Spectrum>& train,
    const std::vector<raman::Spectrum>& test,
    const std::vector<int>& y_train,
    const std::vector<int>& y_test,
    const std::string& preprocessing_name
) {
    raman::NearestCentroidClassifier classifier(raman::DistanceMetric::Euclidean);
    classifier.fit(train);

    ModelEvaluationRow row;
    row.model = "nearest_centroid";
    row.preprocessing = preprocessing_name;

    row.y_train_pred = classifier.predict_batch(train);
    row.y_test_pred = classifier.predict_batch(test);

    row.train_metrics = raman::Evaluation::compute_metrics(y_train, row.y_train_pred);
    row.test_metrics = raman::Evaluation::compute_metrics(y_test, row.y_test_pred);

    row.train_accuracy = row.train_metrics.accuracy;
    row.test_accuracy = row.test_metrics.accuracy;
    row.macro_f1 = row.test_metrics.macro_f1;
    row.weighted_f1 = row.test_metrics.weighted_f1;

    return row;
}

ModelEvaluationRow evaluate_knn_model(
    const std::vector<raman::Spectrum>& train,
    const std::vector<raman::Spectrum>& test,
    const std::vector<int>& y_train,
    const std::vector<int>& y_test,
    int k
) {
    raman::KNNClassifier classifier;
    classifier.fit(train);

    ModelEvaluationRow row;
    row.model = "knn";
    row.preprocessing = "preprocessed";

    row.y_train_pred = classifier.predict_batch(train, k);
    row.y_test_pred = classifier.predict_batch(test, k);

    row.train_metrics = raman::Evaluation::compute_metrics(y_train, row.y_train_pred);
    row.test_metrics = raman::Evaluation::compute_metrics(y_test, row.y_test_pred);

    row.train_accuracy = row.train_metrics.accuracy;
    row.test_accuracy = row.test_metrics.accuracy;
    row.macro_f1 = row.test_metrics.macro_f1;
    row.weighted_f1 = row.test_metrics.weighted_f1;

    return row;
}

void save_model_comparison_csv(const std::vector<ModelEvaluationRow>& rows, const std::filesystem::path& path) {
    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not write model comparison CSV: " + path.string());
    }

    output << "model,preprocessing,train_accuracy,test_accuracy,macro_f1,weighted_f1\n";
    output << std::fixed << std::setprecision(10);

    for (const ModelEvaluationRow& row : rows) {
        output << row.model << ","
               << row.preprocessing << ","
               << row.train_accuracy << ","
               << row.test_accuracy << ","
               << row.macro_f1 << ","
               << row.weighted_f1 << "\n";
    }
}

std::vector<ManifestEntry> load_degradation_manifest(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Could not open degradation manifest: " + path.string());
    }

    std::string header_line;
    if (!std::getline(input, header_line)) {
        throw std::runtime_error("Degradation manifest is empty: " + path.string());
    }

    const std::vector<std::string> header_tokens = split_csv_line(header_line);
    std::size_t idx_type = std::string::npos;
    std::size_t idx_param_name = std::string::npos;
    std::size_t idx_param_value = std::string::npos;
    std::size_t idx_output = std::string::npos;
    std::size_t idx_interp = std::string::npos;

    for (std::size_t i = 0; i < header_tokens.size(); ++i) {
        const std::string key = to_lower(trim(header_tokens[i]));
        if (key == "degradation_type") {
            idx_type = i;
        } else if (key == "parameter_name") {
            idx_param_name = i;
        } else if (key == "parameter_value") {
            idx_param_value = i;
        } else if (key == "output_file") {
            idx_output = i;
        } else if (key == "physical_interpretation") {
            idx_interp = i;
        }
    }

    if (idx_type == std::string::npos || idx_param_name == std::string::npos
        || idx_param_value == std::string::npos || idx_output == std::string::npos) {
        throw std::runtime_error("Manifest is missing required columns");
    }

    std::vector<ManifestEntry> entries;
    std::string line;

    while (std::getline(input, line)) {
        const std::string cleaned = trim(line);
        if (cleaned.empty()) {
            continue;
        }

        const std::vector<std::string> tokens = split_csv_line(cleaned);
        const std::size_t needed = std::max(std::max(idx_type, idx_param_name), std::max(idx_param_value, idx_output));
        if (tokens.size() <= needed) {
            continue;
        }

        ManifestEntry entry;
        entry.degradation_type = tokens[idx_type];
        entry.parameter_name = tokens[idx_param_name];
        entry.parameter_value = tokens[idx_param_value];
        entry.output_file = tokens[idx_output];
        entry.physical_interpretation = (idx_interp < tokens.size()) ? tokens[idx_interp] : "";
        entries.push_back(std::move(entry));
    }

    return entries;
}

void save_robustness_results_csv(
    const std::vector<RobustnessResult>& results,
    const std::filesystem::path& path
) {
    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not write robustness results CSV: " + path.string());
    }

    output << "degradation_type,parameter_name,parameter_value,accuracy,macro_f1,weighted_f1,number_of_samples,output_file\n";
    output << std::fixed << std::setprecision(10);

    for (const RobustnessResult& row : results) {
        output << row.degradation_type << ","
               << row.parameter_name << ","
               << row.parameter_value << ","
               << row.accuracy << ","
               << row.macro_f1 << ","
               << row.weighted_f1 << ","
               << row.number_of_samples << ","
               << row.output_file << "\n";
    }
}

void save_robustness_summary(
    const std::filesystem::path& path,
    const std::string& best_model_name,
    const std::string& best_preprocessing_name,
    const raman::EvaluationMetrics& clean_train_metrics,
    const raman::EvaluationMetrics& clean_test_metrics,
    const std::vector<RobustnessResult>& robustness_results,
    bool degradation_eval_requested
) {
    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not write robustness summary: " + path.string());
    }

    output << "Phase 4 Classification Robustness Summary\n";
    output << "best_model_selected: " << best_model_name << "\n";
    output << "best_model_preprocessing: " << best_preprocessing_name << "\n";
    output << std::fixed << std::setprecision(6);
    output << "clean_train_accuracy: " << clean_train_metrics.accuracy << "\n";
    output << "clean_test_accuracy: " << clean_test_metrics.accuracy << "\n";
    output << "clean_test_macro_f1: " << clean_test_metrics.macro_f1 << "\n";
    output << "clean_test_weighted_f1: " << clean_test_metrics.weighted_f1 << "\n\n";

    if (clean_test_metrics.accuracy < 0.5) {
        output << "warning: clean baseline test accuracy is below 0.5; verify class balance, preprocessing choices, and model capacity.\n\n";
    }

    if (!degradation_eval_requested) {
        output << "degradation_eval: skipped by --run-degradation-eval false\n";
        return;
    }

    if (robustness_results.empty()) {
        output << "degradation_eval: requested, but no valid degraded files were evaluated\n\n";
    } else {
        const auto best_it = std::max_element(
            robustness_results.begin(),
            robustness_results.end(),
            [](const RobustnessResult& a, const RobustnessResult& b) {
                return a.accuracy < b.accuracy;
            }
        );

        const auto worst_it = std::min_element(
            robustness_results.begin(),
            robustness_results.end(),
            [](const RobustnessResult& a, const RobustnessResult& b) {
                return a.accuracy < b.accuracy;
            }
        );

        output << "degradation_rows_evaluated: " << robustness_results.size() << "\n";
        output << "best_degradation_case: "
               << best_it->degradation_type << " "
               << best_it->parameter_name << "=" << best_it->parameter_value
               << " (accuracy=" << best_it->accuracy << ")\n";
        output << "worst_degradation_case: "
               << worst_it->degradation_type << " "
               << worst_it->parameter_name << "=" << worst_it->parameter_value
               << " (accuracy=" << worst_it->accuracy << ")\n\n";
    }

    output << "engineering_interpretation:\n";
    output << "- Lower SNR should reduce classification accuracy as noise obscures spectral fingerprints.\n";
    output << "- Larger FWHM broadening should reduce class separability by smoothing diagnostic peaks.\n";
    output << "- Wavelength shift quantifies calibration and drift robustness.\n";
    output << "- Throughput-only loss can be partially mitigated by normalization, but coupling with noise can remain harmful.\n\n";

    output << "limitation_note:\n";
    output << "- Current Phase 4 degraded evaluation uses degraded spectra generated from training-order samples in Phase 3,\n";
    output << "  so this is a controlled robustness check and not a strict held-out degraded-test benchmark.\n";
    output << "- Phase 5 should evaluate degraded validation/test sets directly.\n";
}

void save_train_fit_metrics_csv(
    const raman::EvaluationMetrics& metrics,
    const std::string& model_name,
    const std::filesystem::path& path
) {
    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not write train-fit metrics CSV: " + path.string());
    }

    output << "model,accuracy,macro_f1,weighted_f1,number_of_samples,number_of_classes\n";
    output << std::fixed << std::setprecision(10)
           << model_name << ","
           << metrics.accuracy << ","
           << metrics.macro_f1 << ","
           << metrics.weighted_f1 << ","
           << metrics.number_of_samples << ","
           << metrics.number_of_classes << "\n";
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        namespace fs = std::filesystem;

        const RuntimeConfig config = parse_args(argc, argv);

        const fs::path repo_root = fs::current_path();
        const fs::path data_dir = repo_root / "data" / "exported_csv";
        const fs::path cpp_output_dir = repo_root / "cpp" / "output";
        const fs::path classification_dir = cpp_output_dir / "classification";

        fs::create_directories(classification_dir);

        const fs::path train_spectra_path = data_dir / "train_spectra.csv";
        const fs::path train_labels_path = data_dir / "train_labels.csv";
        const fs::path test_spectra_path = data_dir / "test_spectra.csv";
        const fs::path test_labels_path = data_dir / "test_labels.csv";
        const fs::path spectral_axis_path = data_dir / "spectral_axis.csv";

        raman::Logger::info("Loading train/test Raman datasets...");

        const std::vector<std::vector<double>> train_spectra_full = raman::CsvLoader::load_spectra_csv(train_spectra_path.string());
        const std::vector<int> train_labels_full = raman::CsvLoader::load_labels_csv(train_labels_path.string());
        const std::vector<std::vector<double>> test_spectra_full = raman::CsvLoader::load_spectra_csv(test_spectra_path.string());
        const std::vector<int> test_labels_full = raman::CsvLoader::load_labels_csv(test_labels_path.string());
        const std::vector<double> spectral_axis = raman::CsvLoader::load_spectral_axis_csv(spectral_axis_path.string());

        if (train_spectra_full.size() != train_labels_full.size()) {
            throw std::runtime_error(
                "Train spectra count (" + std::to_string(train_spectra_full.size()) +
                ") does not match train label count (" + std::to_string(train_labels_full.size()) + ")"
            );
        }
        if (test_spectra_full.size() != test_labels_full.size()) {
            throw std::runtime_error(
                "Test spectra count (" + std::to_string(test_spectra_full.size()) +
                ") does not match test label count (" + std::to_string(test_labels_full.size()) + ")"
            );
        }

        const std::size_t train_used = std::min(config.train_limit, train_spectra_full.size());
        const std::size_t test_used = std::min(config.test_limit, test_spectra_full.size());

        if (train_used == 0 || test_used == 0) {
            throw std::runtime_error("Train/test limits resulted in empty datasets");
        }

        const std::vector<std::size_t> train_indices = select_balanced_indices(train_labels_full, train_used);
        const std::vector<std::size_t> test_indices = select_balanced_indices(test_labels_full, test_used);

        const std::vector<std::vector<double>> train_rows = gather_spectra(train_spectra_full, train_indices);
        const std::vector<int> train_labels = gather_labels(train_labels_full, train_indices);
        const std::vector<std::vector<double>> test_rows = gather_spectra(test_spectra_full, test_indices);
        const std::vector<int> test_labels = gather_labels(test_labels_full, test_indices);

        std::vector<raman::Spectrum> train_raw = raman::CsvLoader::build_spectra(train_rows, train_labels, spectral_axis);
        std::vector<raman::Spectrum> test_raw = raman::CsvLoader::build_spectra(test_rows, test_labels, spectral_axis);

        std::vector<raman::Spectrum> train_preprocessed = train_raw;
        std::vector<raman::Spectrum> test_preprocessed = test_raw;
        raman::Preprocessing::preprocess_dataset(train_preprocessed);
        raman::Preprocessing::preprocess_dataset(test_preprocessed);

        const fs::path debug_report_path = classification_dir / "debug_report.txt";
        write_debug_report(
            debug_report_path,
            train_rows,
            train_labels,
            test_rows,
            test_labels,
            train_raw,
            train_preprocessed,
            test_raw,
            test_preprocessed
        );
        raman::Logger::info("Wrote debug report: " + fs::relative(debug_report_path, repo_root).string());

        const ModelEvaluationRow centroid_raw = evaluate_centroid_model(
            train_raw,
            test_raw,
            train_labels,
            test_labels,
            "raw"
        );

        const ModelEvaluationRow centroid_pre = evaluate_centroid_model(
            train_preprocessed,
            test_preprocessed,
            train_labels,
            test_labels,
            "preprocessed"
        );

        const ModelEvaluationRow knn_pre = evaluate_knn_model(
            train_preprocessed,
            test_preprocessed,
            train_labels,
            test_labels,
            config.k
        );

        const std::vector<ModelEvaluationRow> model_rows = {
            centroid_raw,
            centroid_pre,
            knn_pre,
        };

        const fs::path model_comparison_path = classification_dir / "model_comparison.csv";
        save_model_comparison_csv(model_rows, model_comparison_path);
        raman::Logger::info("Saved model comparison: " + fs::relative(model_comparison_path, repo_root).string());

        const ModelEvaluationRow* selected = nullptr;

        if (config.classifier_choice == "centroid") {
            selected = (centroid_pre.test_accuracy >= centroid_raw.test_accuracy) ? &centroid_pre : &centroid_raw;
        } else if (config.classifier_choice == "knn") {
            selected = &knn_pre;
        } else {
            selected = &centroid_raw;
            for (const ModelEvaluationRow& row : model_rows) {
                if (row.test_accuracy > selected->test_accuracy) {
                    selected = &row;
                }
            }
        }

        if (selected == nullptr) {
            throw std::runtime_error("Failed to select a model for baseline/degradation evaluation");
        }

        const fs::path clean_metrics_path = classification_dir / "clean_baseline_metrics.csv";
        const fs::path clean_cm_path = classification_dir / "confusion_matrix_clean.csv";
        const fs::path train_fit_metrics_path = classification_dir / "train_fit_metrics.csv";
        const fs::path centroids_path = classification_dir / "centroids.csv";

        raman::Evaluation::save_metrics_csv(selected->test_metrics, clean_metrics_path.string());
        save_train_fit_metrics_csv(selected->train_metrics, selected->model + "_" + selected->preprocessing, train_fit_metrics_path);

        const raman::ConfusionMatrix clean_cm = raman::Evaluation::confusion_matrix(test_labels, selected->y_test_pred);
        raman::Evaluation::save_confusion_matrix_csv(clean_cm, clean_cm_path.string());

        // Always save preprocessed centroid fingerprints for interpretability.
        raman::NearestCentroidClassifier centroid_for_export(raman::DistanceMetric::Euclidean);
        centroid_for_export.fit(train_preprocessed);
        centroid_for_export.save_centroids_csv(centroids_path.string());

        raman::Logger::info("Selected model for robustness: " + selected->model + " (" + selected->preprocessing + ")");
        raman::Logger::info("Saved clean baseline metrics to: " + fs::relative(clean_metrics_path, repo_root).string());
        raman::Logger::info("Saved train-fit metrics to: " + fs::relative(train_fit_metrics_path, repo_root).string());

        std::vector<RobustnessResult> robustness_results;

        raman::NearestCentroidClassifier centroid_selected(raman::DistanceMetric::Euclidean);
        raman::KNNClassifier knn_selected;

        const bool selected_is_knn = (selected->model == "knn");
        const bool selected_is_preprocessed = (selected->preprocessing == "preprocessed");

        if (selected_is_knn) {
            knn_selected.fit(train_preprocessed);
        } else {
            const std::vector<raman::Spectrum>& fit_train = selected_is_preprocessed ? train_preprocessed : train_raw;
            centroid_selected.fit(fit_train);
        }

        if (config.run_degradation_eval) {
            const fs::path manifest_path = cpp_output_dir / "degraded" / "degradation_manifest.csv";

            if (!fs::exists(manifest_path)) {
                raman::Logger::warning("Degradation manifest not found; skipping robustness sweep evaluation: " + manifest_path.string());
            } else {
                const std::vector<ManifestEntry> manifest = load_degradation_manifest(manifest_path);
                raman::Logger::info("Evaluating degraded spectra listed in manifest...");

                for (const ManifestEntry& entry : manifest) {
                    fs::path degraded_path(entry.output_file);
                    if (degraded_path.is_relative()) {
                        degraded_path = repo_root / degraded_path;
                    }

                    if (!fs::exists(degraded_path)) {
                        raman::Logger::warning("Missing degraded CSV file, skipping: " + degraded_path.string());
                        continue;
                    }

                    try {
                        const std::vector<std::vector<double>> degraded_rows_full = raman::CsvLoader::load_spectra_csv(degraded_path.string());
                        if (degraded_rows_full.empty()) {
                            raman::Logger::warning("Empty degraded CSV file, skipping: " + degraded_path.string());
                            continue;
                        }

                        if (degraded_rows_full.size() > train_labels_full.size()) {
                            raman::Logger::warning("Degraded file has more rows than available train labels, skipping: " + degraded_path.string());
                            continue;
                        }

                        const std::vector<int> degraded_labels_full(
                            train_labels_full.begin(),
                            train_labels_full.begin() + static_cast<long>(degraded_rows_full.size())
                        );

                        const std::size_t eval_limit = std::min(config.test_limit, degraded_rows_full.size());
                        const std::vector<std::size_t> eval_indices = select_balanced_indices(degraded_labels_full, eval_limit);

                        const std::vector<std::vector<double>> degraded_rows = gather_spectra(degraded_rows_full, eval_indices);
                        const std::vector<int> degraded_labels = gather_labels(degraded_labels_full, eval_indices);

                        std::vector<raman::Spectrum> degraded_spectra = raman::CsvLoader::build_spectra(
                            degraded_rows,
                            degraded_labels,
                            spectral_axis
                        );

                        if (selected_is_preprocessed) {
                            raman::Preprocessing::preprocess_dataset(degraded_spectra);
                        }

                        std::vector<int> y_pred;
                        if (selected_is_knn) {
                            y_pred = knn_selected.predict_batch(degraded_spectra, config.k);
                        } else {
                            y_pred = centroid_selected.predict_batch(degraded_spectra);
                        }

                        const raman::EvaluationMetrics metrics = raman::Evaluation::compute_metrics(degraded_labels, y_pred);

                        robustness_results.push_back(
                            RobustnessResult{
                                entry.degradation_type,
                                entry.parameter_name,
                                entry.parameter_value,
                                metrics.accuracy,
                                metrics.macro_f1,
                                metrics.weighted_f1,
                                metrics.number_of_samples,
                                entry.output_file
                            }
                        );

                        raman::Logger::info("  evaluated " + entry.output_file + " using " + std::to_string(metrics.number_of_samples) + " samples");
                    } catch (const std::exception& ex) {
                        raman::Logger::warning("Failed evaluating degraded file " + degraded_path.string() + ": " + ex.what());
                    }
                }
            }
        } else {
            raman::Logger::info("Degradation evaluation disabled by --run-degradation-eval false");
        }

        const fs::path robustness_csv_path = classification_dir / "degradation_robustness_results.csv";
        const fs::path robustness_summary_path = classification_dir / "degradation_robustness_summary.txt";

        save_robustness_results_csv(robustness_results, robustness_csv_path);
        save_robustness_summary(
            robustness_summary_path,
            selected->model,
            selected->preprocessing,
            selected->train_metrics,
            selected->test_metrics,
            robustness_results,
            config.run_degradation_eval
        );

        raman::Logger::info("Saved degradation robustness results to: " + fs::relative(robustness_csv_path, repo_root).string());
        raman::Logger::info("Saved degradation robustness summary to: " + fs::relative(robustness_summary_path, repo_root).string());

        std::cout << "\nPhase 4 summary\n";
        std::cout << "  train samples used: " << train_labels.size() << "\n";
        std::cout << "  test samples used: " << test_labels.size() << "\n";
        std::cout << "  selected model: " << selected->model << " (" << selected->preprocessing << ")\n";
        std::cout << std::fixed << std::setprecision(4)
                  << "  clean train accuracy: " << selected->train_metrics.accuracy << "\n"
                  << "  clean test accuracy: " << selected->test_metrics.accuracy << "\n"
                  << "  clean test macro_f1: " << selected->test_metrics.macro_f1 << "\n"
                  << "  clean test weighted_f1: " << selected->test_metrics.weighted_f1 << "\n";

        raman::Logger::info("raman_cpp_pipeline completed successfully.");
        return 0;
    } catch (const std::exception& ex) {
        raman::Logger::error(std::string("Pipeline failed: ") + ex.what());
        return 1;
    }
}
