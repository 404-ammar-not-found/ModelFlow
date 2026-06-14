#pragma once

#include <string>

namespace modelflow::classifier {

class PrimaryVerbStep {
public:
    std::string operator()(const std::string& text) const;
};

}  // namespace modelflow::classifier

