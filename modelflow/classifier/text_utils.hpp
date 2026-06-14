#pragma once

#include <string>

namespace modelflow::classifier {

std::string to_lower(std::string value);
bool contains(const std::string& haystack, const std::string& needle);
bool ends_with(const std::string& value, const std::string& suffix);

}  // namespace modelflow::classifier

