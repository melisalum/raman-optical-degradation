#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "Spectrum.hpp"

namespace raman {

enum class DistanceMetric {
    Euclidean,
    Cosine
};

class NearestCentroidClassifier {
public:
    explicit NearestCentroidClassifier(DistanceMetric metric = DistanceMetric::Euclidean);

    void fit(const std::vector<Spectrum>& training_data);
    int predict(const Spectrum& sample) const;
    std::vector<int> predict_batch(const std::vector<Spectrum>& samples) const;

    void save_centroids_csv(const std::string& path) const;

    bool is_fitted() const noexcept;
    std::size_t feature_count() const noexcept;

private:
    double distance(const std::vector<double>& a, const std::vector<double>& b) const;

    DistanceMetric metric_;
    std::map<int, std::vector<double>> centroids_;
    std::size_t feature_count_ = 0;
    bool fitted_ = false;
};

class KNNClassifier {
public:
    void fit(const std::vector<Spectrum>& training_data);

    int predict(const Spectrum& sample, int k = 3) const;
    std::vector<int> predict_batch(const std::vector<Spectrum>& samples, int k = 3) const;

    bool is_fitted() const noexcept;
    std::size_t feature_count() const noexcept;

private:
    double squared_euclidean_distance(const std::vector<double>& a, const std::vector<double>& b) const;

    std::vector<std::vector<double>> train_features_;
    std::vector<int> train_labels_;
    std::size_t feature_count_ = 0;
    bool fitted_ = false;
};

} // namespace raman
