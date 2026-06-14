#include "normalizer.hpp"

#include <algorithm>

namespace modelflow::classifier {

double Normalizer::clamp01(double value) {
    return std::max(0.0, std::min(1.0, value));
}

NormalizedPromptVector Normalizer::operator()(const PromptFeatures& features) const {
    NormalizedPromptVector vector;
    vector.token_count = clamp01(static_cast<double>(features.token_count) / 256.0);
    vector.code_block_count = clamp01(static_cast<double>(features.code_block_count) / 8.0);
    vector.has_traceback = features.has_traceback ? 1.0 : 0.0;
    vector.primary_verb_debug = features.primary_verb == "debug" ? 1.0 : 0.0;
    vector.primary_verb_other = features.primary_verb.empty() || features.primary_verb == "debug" ? 0.0 : 1.0;
    vector.detected_language[static_cast<std::size_t>(features.detected_language)] = 1.0;
    vector.lexical_entropy = clamp01(features.lexical_entropy / 8.0);
    vector.sim_entropy = clamp01(features.sim_entropy);
    vector.high_confidence = features.high_confidence ? 1.0 : 0.0;
    return vector;
}

}  // namespace modelflow::classifier

