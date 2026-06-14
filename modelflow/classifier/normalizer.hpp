#pragma once

#include "feature_types.hpp"

namespace modelflow::classifier {

class Normalizer {
public:
    NormalizedPromptVector operator()(const PromptFeatures& features) const;

private:
    static double clamp01(double value);
};

}  // namespace modelflow::classifier

