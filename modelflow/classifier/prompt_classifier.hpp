#pragma once

#include "entropy_step.hpp"
#include "feature_types.hpp"
#include "language_detection_step.hpp"
#include "normalizer.hpp"
#include "primary_verb_step.hpp"
#include "routing_step.hpp"
#include "token_count_step.hpp"
#include "traceback_step.hpp"
#include "code_block_step.hpp"

#include <string>

namespace modelflow::classifier {

class PromptClassifier {
public:
    explicit PromptClassifier(std::string model_path = "");

    PromptFeatures extract(const PromptContext& context) const;
    NormalizedPromptVector normalize(const PromptFeatures& features) const;

private:
    TokenCountStep token_count_step_;
    CodeBlockStep code_block_step_;
    TracebackStep traceback_step_;
    PrimaryVerbStep primary_verb_step_;
    LanguageDetectionStep language_detection_step_;
    EntropyStep entropy_step_;
    RoutingStep routing_step_;
    Normalizer normalizer_;
};

}  // namespace modelflow::classifier

