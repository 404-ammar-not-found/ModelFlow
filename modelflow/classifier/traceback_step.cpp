#include "traceback_step.hpp"

#include "text_utils.hpp"

namespace modelflow::classifier {

bool TracebackStep::operator()(const std::string& text) const {
    const auto lower = to_lower(text);
    return contains(lower, "traceback") || contains(lower, "stack trace") || contains(lower, "exception:");
}

}  // namespace modelflow::classifier

