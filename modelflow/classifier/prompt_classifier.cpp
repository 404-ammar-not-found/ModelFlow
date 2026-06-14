#include "prompt_classifier.hpp"

#include <utility>

namespace modelflow::classifier {

PromptClassifier::PromptClassifier(std::string model_path)
    : token_count_step_(std::move(model_path)) {}

PromptFeatures PromptClassifier::extract(const PromptContext& context) const {
    PromptFeatures features;
    features.token_count = token_count_step_(context.text);
    features.code_block_count = code_block_step_(context.text);
    features.has_traceback = traceback_step_(context.text);
    features.primary_verb = primary_verb_step_(context.text);
    features.detected_language = language_detection_step_(context);
    features.lexical_entropy = entropy_step_.lexical(context.text);
    features.sim_entropy = entropy_step_.similarity(context.text, features.token_count);
    features.high_confidence = routing_step_.high_confidence(features);
    features.routed_bucket = routing_step_.route_bucket(features);
    return features;
}

NormalizedPromptVector PromptClassifier::normalize(const PromptFeatures& features) const {
    return normalizer_(features);
}

}  // namespace modelflow::classifier

