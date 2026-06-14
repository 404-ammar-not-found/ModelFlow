#include "routing_step.hpp"

namespace modelflow::classifier {

bool RoutingStep::high_confidence(const PromptFeatures& features) const {
    if (features.has_traceback && features.code_block_count > 0 && features.primary_verb == "debug") {
        return true;
    }
    if (features.detected_language != DetectedLanguage::Unknown && features.code_block_count > 0) {
        return features.lexical_entropy < 3.5;
    }
    return features.token_count <= 24 && features.lexical_entropy < 2.2;
}

std::string RoutingStep::route_bucket(const PromptFeatures& features) const {
    if (features.has_traceback && features.code_block_count > 0 && features.primary_verb == "debug") {
        return "debug";
    }
    if (features.detected_language != DetectedLanguage::Unknown) {
        return "code";
    }
    if (features.lexical_entropy < 2.5) {
        return "haiku";
    }
    if (features.sim_entropy > 0.25) {
        return "escalate";
    }
    return "general";
}

}  // namespace modelflow::classifier

