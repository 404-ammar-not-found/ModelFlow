#pragma once

#include "feature_types.hpp"

#include <cstddef>
#include <string>

namespace modelflow::classifier {

class RoutingStep {
public:
    bool high_confidence(const PromptFeatures& features) const;
    std::string route_bucket(const PromptFeatures& features) const;
};

}  // namespace modelflow::classifier
