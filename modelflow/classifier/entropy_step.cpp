#include "entropy_step.hpp"

#include <cmath>
#include <sstream>
#include <unordered_map>

#include "text_utils.hpp"

namespace modelflow::classifier {
namespace {

double shannon_entropy_from_words(const std::string& text) {
    std::istringstream stream(text);
    std::unordered_map<std::string, std::size_t> counts;
    std::string word;
    std::size_t total = 0;

    while (stream >> word) {
        ++counts[to_lower(word)];
        ++total;
    }

    if (total == 0) {
        return 0.0;
    }

    double entropy = 0.0;
    for (const auto& entry : counts) {
        const double p = static_cast<double>(entry.second) / static_cast<double>(total);
        entropy -= p * std::log2(p);
    }
    return entropy;
}

}  // namespace

double EntropyStep::lexical(const std::string& text) const {
    return shannon_entropy_from_words(text);
}

double EntropyStep::similarity(const std::string& text, std::size_t token_count) const {
    const auto entropy = shannon_entropy_from_words(text);
    if (entropy == 0.0) {
        return 0.0;
    }
    return entropy / static_cast<double>(token_count == 0 ? 1 : token_count);
}

}  // namespace modelflow::classifier

