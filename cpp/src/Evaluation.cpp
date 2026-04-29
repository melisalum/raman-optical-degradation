#include "Evaluation.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <stdexcept>

namespace raman {

double Evaluation::accuracy(const std::vector<int>& y_true, const std::vector<int>& y_pred) {
    if (y_true.size() != y_pred.size()) {
        throw std::runtime_error("accuracy requires y_true and y_pred of equal size");
    }
    if (y_true.empty()) {
        throw std::runtime_error("accuracy requires at least one sample");
    }

    std::size_t correct = 0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        if (y_true[i] == y_pred[i]) {
            ++correct;
        }
    }

    return static_cast<double>(correct) / static_cast<double>(y_true.size());
}

ConfusionMatrix Evaluation::confusion_matrix(const std::vector<int>& y_true, const std::vector<int>& y_pred) {
    if (y_true.size() != y_pred.size()) {
        throw std::runtime_error("confusion_matrix requires y_true and y_pred of equal size");
    }
    if (y_true.empty()) {
        throw std::runtime_error("confusion_matrix requires at least one sample");
    }

    std::set<int> label_set;
    for (const int label : y_true) {
        label_set.insert(label);
    }
    for (const int label : y_pred) {
        label_set.insert(label);
    }

    ConfusionMatrix cm;
    cm.labels.assign(label_set.begin(), label_set.end());

    std::map<int, std::size_t> label_to_index;
    for (std::size_t i = 0; i < cm.labels.size(); ++i) {
        label_to_index[cm.labels[i]] = i;
    }

    cm.matrix.assign(cm.labels.size(), std::vector<std::size_t>(cm.labels.size(), 0));

    for (std::size_t i = 0; i < y_true.size(); ++i) {
        const std::size_t true_idx = label_to_index.at(y_true[i]);
        const std::size_t pred_idx = label_to_index.at(y_pred[i]);
        cm.matrix[true_idx][pred_idx] += 1;
    }

    return cm;
}

double Evaluation::macro_f1(const std::vector<int>& y_true, const std::vector<int>& y_pred) {
    return compute_metrics(y_true, y_pred).macro_f1;
}

double Evaluation::weighted_f1(const std::vector<int>& y_true, const std::vector<int>& y_pred) {
    return compute_metrics(y_true, y_pred).weighted_f1;
}

EvaluationMetrics Evaluation::compute_metrics(const std::vector<int>& y_true, const std::vector<int>& y_pred) {
    const ConfusionMatrix cm = confusion_matrix(y_true, y_pred);

    const std::size_t classes = cm.labels.size();
    const std::size_t n_samples = y_true.size();

    double macro_sum = 0.0;
    double weighted_sum = 0.0;

    for (std::size_t i = 0; i < classes; ++i) {
        const double tp = static_cast<double>(cm.matrix[i][i]);

        double fp = 0.0;
        double fn = 0.0;
        double support = 0.0;

        for (std::size_t r = 0; r < classes; ++r) {
            if (r != i) {
                fp += static_cast<double>(cm.matrix[r][i]);
            }
            support += static_cast<double>(cm.matrix[i][r]);
        }

        for (std::size_t c = 0; c < classes; ++c) {
            if (c != i) {
                fn += static_cast<double>(cm.matrix[i][c]);
            }
        }

        const double precision_denom = tp + fp;
        const double recall_denom = tp + fn;

        const double precision = (precision_denom > 0.0) ? (tp / precision_denom) : 0.0;
        const double recall = (recall_denom > 0.0) ? (tp / recall_denom) : 0.0;

        const double f1_denom = precision + recall;
        const double f1 = (f1_denom > 0.0) ? (2.0 * precision * recall / f1_denom) : 0.0;

        macro_sum += f1;
        weighted_sum += f1 * (support / static_cast<double>(n_samples));
    }

    EvaluationMetrics metrics;
    metrics.accuracy = accuracy(y_true, y_pred);
    metrics.macro_f1 = macro_sum / static_cast<double>(classes);
    metrics.weighted_f1 = weighted_sum;
    metrics.number_of_samples = n_samples;
    metrics.number_of_classes = classes;
    return metrics;
}

void Evaluation::save_confusion_matrix_csv(const ConfusionMatrix& cm, const std::string& path) {
    if (cm.labels.empty() || cm.matrix.empty()) {
        throw std::runtime_error("Cannot save empty confusion matrix");
    }

    std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not open confusion matrix CSV for writing: " + path);
    }

    output << "true_label";
    for (const int label : cm.labels) {
        output << ",pred_" << label;
    }
    output << "\n";

    for (std::size_t i = 0; i < cm.labels.size(); ++i) {
        output << cm.labels[i];
        for (const std::size_t count : cm.matrix[i]) {
            output << "," << count;
        }
        output << "\n";
    }
}

void Evaluation::save_metrics_csv(const EvaluationMetrics& metrics, const std::string& path) {
    std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not open metrics CSV for writing: " + path);
    }

    output << "accuracy,macro_f1,weighted_f1,number_of_samples,number_of_classes\n";
    output << std::fixed << std::setprecision(10)
           << metrics.accuracy << ","
           << metrics.macro_f1 << ","
           << metrics.weighted_f1 << ","
           << metrics.number_of_samples << ","
           << metrics.number_of_classes << "\n";
}

} // namespace raman
