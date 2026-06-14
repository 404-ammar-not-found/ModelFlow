#pragma once

#include "feature_types.hpp"

#include <string>

namespace modelflow::classifier {

class LanguageDetectionStep {
public:
    DetectedLanguage operator()(const PromptContext& context) const;
};

}  // namespace modelflow::classifier

