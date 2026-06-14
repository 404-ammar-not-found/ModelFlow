#include "code_block_step.hpp"

namespace modelflow::classifier {

std::size_t CodeBlockStep::operator()(const std::string& text) const {
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = text.find("```", pos)) != std::string::npos) {
        ++count;
        pos += 3;
    }
    return count > 0 ? count / 2 : 0;
}

}  // namespace modelflow::classifier

