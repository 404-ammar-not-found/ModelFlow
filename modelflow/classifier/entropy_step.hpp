#pragma once

#include <cstddef>
#include <string>

namespace modelflow::classifier {

class EntropyStep {
public:
    double lexical(const std::string& text) const;
    double similarity(const std::string& text, std::size_t token_count) const;
};

}  // namespace modelflow::classifier
