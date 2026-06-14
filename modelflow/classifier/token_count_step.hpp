#pragma once

#include "feature_types.hpp"

#include <cstddef>
#include <string>

namespace sentencepiece {
class SentencePieceProcessor;
}

namespace modelflow::classifier {

class TokenCountStep {
public:
    explicit TokenCountStep(std::string model_path = "");
    ~TokenCountStep();

    TokenCountStep(const TokenCountStep&) = delete;
    TokenCountStep& operator=(const TokenCountStep&) = delete;
    TokenCountStep(TokenCountStep&&) noexcept;
    TokenCountStep& operator=(TokenCountStep&&) noexcept;

    std::size_t operator()(const std::string& text) const;

private:
    std::string model_path_;
    sentencepiece::SentencePieceProcessor* processor_;
    bool has_sentencepiece_model_;
};

}  // namespace modelflow::classifier

