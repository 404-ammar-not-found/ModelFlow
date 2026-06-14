#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace modelflow::classifier {

enum class DetectedLanguage : std::uint8_t {
    Unknown = 0,
    Python,
    Ruby,
    JavaScript,
    TypeScript,
    Cpp,
    Java,
    Go,
    Rust,
    Bash,
};

struct PromptAttachment {
    std::string filename;
    std::string content;
};

struct PromptContext {
    std::string text;
    std::vector<PromptAttachment> attachments;
};

struct PromptFeatures {
    std::size_t token_count = 0;
    std::size_t code_block_count = 0;
    bool has_traceback = false;
    std::string primary_verb;
    DetectedLanguage detected_language = DetectedLanguage::Unknown;
    double lexical_entropy = 0.0;
    double sim_entropy = 0.0;
    bool high_confidence = false;
    std::string routed_bucket;
};

struct NormalizedPromptVector {
    double token_count = 0.0;
    double code_block_count = 0.0;
    double has_traceback = 0.0;
    double primary_verb_debug = 0.0;
    double primary_verb_other = 0.0;
    double detected_language[10] = {0.0};
    double lexical_entropy = 0.0;
    double sim_entropy = 0.0;
    double high_confidence = 0.0;
};

}  // namespace modelflow::classifier

