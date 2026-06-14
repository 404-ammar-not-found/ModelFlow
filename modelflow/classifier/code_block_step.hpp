#pragma once

#include <cstddef>
#include <string>

namespace modelflow::classifier {

class CodeBlockStep {
public:
    std::size_t operator()(const std::string& text) const;
};

}  // namespace modelflow::classifier
