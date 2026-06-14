#include "token_count_step.hpp"

#include <sstream>
#include <utility>
#include <vector>

#ifdef MODEL_FLOW_USE_SENTENCEPIECE
#include <sentencepiece_processor.h>
#endif

namespace modelflow::classifier {

TokenCountStep::TokenCountStep(std::string model_path)
    : model_path_(std::move(model_path)), processor_(nullptr), has_sentencepiece_model_(false) {
#ifdef MODEL_FLOW_USE_SENTENCEPIECE
    if (!model_path_.empty()) {
        processor_ = new sentencepiece::SentencePieceProcessor();
        has_sentencepiece_model_ = processor_->Load(model_path_).ok();
        if (!has_sentencepiece_model_) {
            delete processor_;
            processor_ = nullptr;
        }
    }
#endif
}

TokenCountStep::~TokenCountStep() {
    delete processor_;
}

TokenCountStep::TokenCountStep(TokenCountStep&& other) noexcept
    : model_path_(std::move(other.model_path_)),
      processor_(other.processor_),
      has_sentencepiece_model_(other.has_sentencepiece_model_) {
    other.processor_ = nullptr;
    other.has_sentencepiece_model_ = false;
}

TokenCountStep& TokenCountStep::operator=(TokenCountStep&& other) noexcept {
    if (this != &other) {
        delete processor_;
        model_path_ = std::move(other.model_path_);
        processor_ = other.processor_;
        has_sentencepiece_model_ = other.has_sentencepiece_model_;
        other.processor_ = nullptr;
        other.has_sentencepiece_model_ = false;
    }
    return *this;
}

std::size_t TokenCountStep::operator()(const std::string& text) const {
#ifdef MODEL_FLOW_USE_SENTENCEPIECE
    if (has_sentencepiece_model_ && processor_ != nullptr) {
        std::vector<std::string> pieces;
        const auto status = processor_->Encode(text, &pieces);
        if (status.ok()) {
            return pieces.size();
        }
    }
#endif

    std::istringstream stream(text);
    std::string token;
    std::size_t count = 0;
    while (stream >> token) {
        ++count;
    }
    return count;
}

}  // namespace modelflow::classifier

