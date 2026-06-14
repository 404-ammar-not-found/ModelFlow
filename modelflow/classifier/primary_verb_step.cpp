#include "primary_verb_step.hpp"

#include <sstream>

#include "text_utils.hpp"

namespace modelflow::classifier {

std::string PrimaryVerbStep::operator()(const std::string& text) const {
    std::istringstream stream(to_lower(text));
    std::string word;
    stream >> word;
    return word;
}

}  // namespace modelflow::classifier

