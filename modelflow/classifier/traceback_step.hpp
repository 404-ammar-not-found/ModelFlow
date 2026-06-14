#pragma once

#include <string>

namespace modelflow::classifier {

class TracebackStep {
public:
    bool operator()(const std::string& text) const;
};

}  // namespace modelflow::classifier

