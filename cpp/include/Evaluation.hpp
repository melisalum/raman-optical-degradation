#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace raman {

struct ConfusionMatrix {
    std::vector<int> labels;
    std::vector<std::vector<std::size_t>> matrix;
};

struct EvaluationMetrics {
    double accuracy = 0.0;
    double macro_f1 = 0.0;
    double weighted_f1 = 0.0;
    std::size_t number_of_samples = 0;
    std::size_t number_of_classes = 0;
};

class Evaluation {
public:
    static double accuracy(const std::vector<int>& y_true, const std::vector<int>& y_pred);
    static ConfusionMatrix confusion_matrix(const std::vector<int>& y_true, const std::vector<int>& y_pred);
    static double macro_f1(const std::vector<int>& y_true, const std::vector<int>& y_pred);
    static double weighted_f1(const std::vector<int>& y_true, const std::vector<int>& y_pred);

    static EvaluationMetrics compute_metrics(const std::vector<int>& y_true, const std::vector<int>& y_pred);

    static void save_confusion_matrix_csv(const ConfusionMatrix& cm, const std::string& path);
    static void save_metrics_csv(const EvaluationMetrics& metrics, const std::string& path);
};

} // namespace raman
