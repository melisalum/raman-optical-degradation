#include "Classifier.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace raman {

NearestCentroidClassifier::NearestCentroidClassifier(const DistanceMetric metric)
    : metric_(metric) {
}

void NearestCentroidClassifier::fit(const std::vector<Spectrum>& training_data) {
    if (training_data.empty()) {
        throw std::runtime_error("Cannot fit NearestCentroidClassifier on empty training data");
    }

    const std::size_t features = training_data.front().size();
    if (features == 0) {
        throw std::runtime_error("Training data has zero features");
    }

    std::map<int, std::vector<double>> sums;
    std::map<int, std::size_t> counts;

    for (const Spectrum& sample : training_data) {
        if (sample.size() != features) {
            throw std::runtime_error("Inconsistent feature length in training data");
        }

        std::vector<double>& centroid_sum = sums[sample.label_id];
        if (centroid_sum.empty()) {
            centroid_sum.assign(features, 0.0);
        }

        for (std::size_t i = 0; i < features; ++i) {
            centroid_sum[i] += sample.intensity[i];
        }
        counts[sample.label_id] += 1;
    }

    centroids_.clear();

    for (const auto& [label_id, sum_values] : sums) {
        const std::size_t count = counts[label_id];
        if (count == 0) {
            continue;
        }

        std::vector<double> centroid(sum_values.size(), 0.0);
        for (std::size_t i = 0; i < sum_values.size(); ++i) {
            centroid[i] = sum_values[i] / static_cast<double>(count);
        }

        centroids_[label_id] = std::move(centroid);
    }

    if (centroids_.empty()) {
        throw std::runtime_error("Failed to compute class centroids from training data");
    }

    feature_count_ = features;
    fitted_ = true;
}

int NearestCentroidClassifier::predict(const Spectrum& sample) const {
    if (!fitted_) {
        throw std::runtime_error("NearestCentroidClassifier.predict called before fit");
    }

    if (sample.size() != feature_count_) {
        throw std::runtime_error("Sample feature length does not match fitted centroid feature length");
    }

    int best_label = centroids_.begin()->first;
    double best_distance = std::numeric_limits<double>::infinity();

    for (const auto& [label_id, centroid] : centroids_) {
        const double d = distance(sample.intensity, centroid);
        if (d < best_distance) {
            best_distance = d;
            best_label = label_id;
        }
    }

    return best_label;
}

std::vector<int> NearestCentroidClassifier::predict_batch(const std::vector<Spectrum>& samples) const {
    if (!fitted_) {
        throw std::runtime_error("NearestCentroidClassifier.predict_batch called before fit");
    }

    std::vector<int> predictions;
    predictions.reserve(samples.size());

    for (const Spectrum& sample : samples) {
        predictions.push_back(predict(sample));
    }

    return predictions;
}

void NearestCentroidClassifier::save_centroids_csv(const std::string& path) const {
    if (!fitted_) {
        throw std::runtime_error("Cannot save centroids before model is fitted");
    }

    std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Could not open centroid CSV for writing: " + path);
    }

    output << "label_id";
    for (std::size_t i = 0; i < feature_count_; ++i) {
        output << ",feature_" << std::setw(4) << std::setfill('0') << i;
    }
    output << "\n";

    output << std::fixed << std::setprecision(10);
    for (const auto& [label_id, centroid] : centroids_) {
        output << label_id;
        for (const double value : centroid) {
            output << "," << value;
        }
        output << "\n";
    }
}

bool NearestCentroidClassifier::is_fitted() const noexcept {
    return fitted_;
}

std::size_t NearestCentroidClassifier::feature_count() const noexcept {
    return feature_count_;
}

double NearestCentroidClassifier::distance(const std::vector<double>& a, const std::vector<double>& b) const {
    if (a.size() != b.size()) {
        throw std::runtime_error("Distance calculation requires equal-length vectors");
    }

    if (metric_ == DistanceMetric::Euclidean) {
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double diff = a[i] - b[i];
            sum_sq += diff * diff;
        }
        return sum_sq;
    }

    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;

    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    if (norm_a == 0.0 || norm_b == 0.0) {
        return 1.0;
    }

    const double cosine_similarity = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
    return 1.0 - cosine_similarity;
}

void KNNClassifier::fit(const std::vector<Spectrum>& training_data) {
    if (training_data.empty()) {
        throw std::runtime_error("Cannot fit KNNClassifier on empty training data");
    }

    feature_count_ = training_data.front().size();
    if (feature_count_ == 0) {
        throw std::runtime_error("Training data has zero features");
    }

    train_features_.clear();
    train_labels_.clear();
    train_features_.reserve(training_data.size());
    train_labels_.reserve(training_data.size());

    for (const Spectrum& sample : training_data) {
        if (sample.size() != feature_count_) {
            throw std::runtime_error("Inconsistent feature length in KNN training data");
        }

        train_features_.push_back(sample.intensity);
        train_labels_.push_back(sample.label_id);
    }

    fitted_ = true;
}

int KNNClassifier::predict(const Spectrum& sample, int k) const {
    if (!fitted_) {
        throw std::runtime_error("KNNClassifier.predict called before fit");
    }
    if (sample.size() != feature_count_) {
        throw std::runtime_error("Sample feature length does not match KNN training feature length");
    }
    if (k <= 0) {
        throw std::invalid_argument("KNN k must be positive");
    }

    const std::size_t k_use = std::min(static_cast<std::size_t>(k), train_features_.size());

    std::vector<std::pair<double, int>> distances;
    distances.reserve(train_features_.size());

    for (std::size_t i = 0; i < train_features_.size(); ++i) {
        const double dist = squared_euclidean_distance(sample.intensity, train_features_[i]);
        distances.emplace_back(dist, train_labels_[i]);
    }

    std::partial_sort(
        distances.begin(),
        distances.begin() + static_cast<std::ptrdiff_t>(k_use),
        distances.end(),
        [](const auto& a, const auto& b) {
            return a.first < b.first;
        }
    );

    std::unordered_map<int, std::size_t> vote_counts;
    std::unordered_map<int, double> vote_distance_sums;

    for (std::size_t i = 0; i < k_use; ++i) {
        const int label = distances[i].second;
        vote_counts[label] += 1;
        vote_distance_sums[label] += distances[i].first;
    }

    int best_label = distances.front().second;
    std::size_t best_votes = 0;
    double best_distance_sum = std::numeric_limits<double>::infinity();

    for (const auto& [label, count] : vote_counts) {
        const double distance_sum = vote_distance_sums[label];
        if (count > best_votes || (count == best_votes && distance_sum < best_distance_sum)) {
            best_label = label;
            best_votes = count;
            best_distance_sum = distance_sum;
        }
    }

    return best_label;
}

std::vector<int> KNNClassifier::predict_batch(const std::vector<Spectrum>& samples, int k) const {
    if (!fitted_) {
        throw std::runtime_error("KNNClassifier.predict_batch called before fit");
    }

    std::vector<int> predictions;
    predictions.reserve(samples.size());

    for (const Spectrum& sample : samples) {
        predictions.push_back(predict(sample, k));
    }

    return predictions;
}

bool KNNClassifier::is_fitted() const noexcept {
    return fitted_;
}

std::size_t KNNClassifier::feature_count() const noexcept {
    return feature_count_;
}

double KNNClassifier::squared_euclidean_distance(const std::vector<double>& a, const std::vector<double>& b) const {
    if (a.size() != b.size()) {
        throw std::runtime_error("KNN distance calculation requires equal-length vectors");
    }

    double sum_sq = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = a[i] - b[i];
        sum_sq += diff * diff;
    }

    return sum_sq;
}

} // namespace raman
