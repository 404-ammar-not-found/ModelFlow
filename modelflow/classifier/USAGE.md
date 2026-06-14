# C++ classifier usage

Build with CMake:

```bash
cmake -S . -B build
cmake --build build
```

If SentencePiece is installed and discoverable by CMake, `PromptClassifier`
will use it for token counting. Otherwise it falls back to whitespace tokenization.

Example:

```cpp
#include "modelflow/classifier/prompt_classifier.hpp"

int main() {
    modelflow::classifier::PromptClassifier classifier("/path/to/model.model");
    auto result = classifier.classify("Hello world");
}
```

