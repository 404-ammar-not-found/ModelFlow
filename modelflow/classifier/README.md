# C++ Prompt Classifier

This folder now contains a C++ implementation of `PromptClassifier`.

Files:
- `prompt_classifier.hpp`
- `prompt_classifier.cpp`
- `USAGE.md`

The implementation uses SentencePiece when available at build time and falls back
to whitespace token counting if the library or model is unavailable.
