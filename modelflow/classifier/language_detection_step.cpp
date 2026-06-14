#include "language_detection_step.hpp"

#include "text_utils.hpp"

namespace modelflow::classifier {
namespace {

DetectedLanguage detect_from_filename(const std::string& filename) {
    const auto lower = to_lower(filename);
    if (ends_with(lower, ".py")) return DetectedLanguage::Python;
    if (ends_with(lower, ".rb")) return DetectedLanguage::Ruby;
    if (ends_with(lower, ".js")) return DetectedLanguage::JavaScript;
    if (ends_with(lower, ".ts")) return DetectedLanguage::TypeScript;
    if (ends_with(lower, ".cpp") || ends_with(lower, ".cc") || ends_with(lower, ".cxx") || ends_with(lower, ".hpp") ||
        ends_with(lower, ".h")) return DetectedLanguage::Cpp;
    if (ends_with(lower, ".java")) return DetectedLanguage::Java;
    if (ends_with(lower, ".go")) return DetectedLanguage::Go;
    if (ends_with(lower, ".rs")) return DetectedLanguage::Rust;
    if (ends_with(lower, ".sh") || ends_with(lower, ".bash")) return DetectedLanguage::Bash;
    return DetectedLanguage::Unknown;
}

DetectedLanguage detect_from_fence(const std::string& text) {
    const auto lower = to_lower(text);
    if (contains(lower, "```python")) return DetectedLanguage::Python;
    if (contains(lower, "```ruby")) return DetectedLanguage::Ruby;
    if (contains(lower, "```typescript")) return DetectedLanguage::TypeScript;
    if (contains(lower, "```javascript")) return DetectedLanguage::JavaScript;
    if (contains(lower, "```cpp") || contains(lower, "```c++")) return DetectedLanguage::Cpp;
    if (contains(lower, "```java")) return DetectedLanguage::Java;
    if (contains(lower, "```go")) return DetectedLanguage::Go;
    if (contains(lower, "```rust")) return DetectedLanguage::Rust;
    if (contains(lower, "```bash") || contains(lower, "```sh")) return DetectedLanguage::Bash;
    return DetectedLanguage::Unknown;
}

DetectedLanguage detect_from_keywords(const std::string& text) {
    const auto lower = to_lower(text);
    if (contains(lower, "def ") || contains(lower, "import ") || contains(lower, "self")) return DetectedLanguage::Python;
    if (contains(lower, "puts ") || contains(lower, "end")) return DetectedLanguage::Ruby;
    if (contains(lower, "function ") || contains(lower, "const ") || contains(lower, "=>")) return DetectedLanguage::JavaScript;
    if (contains(lower, "interface ") || contains(lower, ": string")) return DetectedLanguage::TypeScript;
    if (contains(lower, "#include") || contains(lower, "std::") || contains(lower, "int main")) return DetectedLanguage::Cpp;
    if (contains(lower, "public static void main") || contains(lower, "class ")) return DetectedLanguage::Java;
    if (contains(lower, "package main") || contains(lower, "fmt.")) return DetectedLanguage::Go;
    if (contains(lower, "fn ") || contains(lower, "let ")) return DetectedLanguage::Rust;
    if (contains(lower, "echo ") || contains(lower, "chmod")) return DetectedLanguage::Bash;
    return DetectedLanguage::Unknown;
}

}  // namespace

DetectedLanguage LanguageDetectionStep::operator()(const PromptContext& context) const {
    for (const auto& attachment : context.attachments) {
        const auto by_filename = detect_from_filename(attachment.filename);
        if (by_filename != DetectedLanguage::Unknown) {
            return by_filename;
        }
    }

    const auto by_fence = detect_from_fence(context.text);
    if (by_fence != DetectedLanguage::Unknown) {
        return by_fence;
    }

    for (const auto& attachment : context.attachments) {
        const auto by_content = detect_from_keywords(attachment.content);
        if (by_content != DetectedLanguage::Unknown) {
            return by_content;
        }
    }

    return detect_from_keywords(context.text);
}

}  // namespace modelflow::classifier

