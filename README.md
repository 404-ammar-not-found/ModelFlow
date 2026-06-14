# ModelFlow

ModelFlow is a lightweight Python library for routing prompts to the right LLM model before you call an API. It classifies a prompt, compares the classifier confidence with a configurable threshold, and returns a route decision your own pipeline can use.

It does not call an LLM provider by default. The library is designed to sit in front of OpenAI, Anthropic, local models, or any internal inference service.

## Install

```bash
pip install -e .
```

ModelFlow works without third-party ML dependencies by using a pure-Python fallback classifier. To use the bundled scikit-learn random forest path, install the optional extra:

```bash
pip install -e ".[sklearn]"
```

## Quick Start

```python
from modelflow import Controller

router = Controller(threshold=0.55)
decision = router.classify("Refactor this entire codebase")

print(decision.output_type)
print(decision.predicted_output_type)
print(decision.model)
print(decision.confidence)
```

Default output types:

```text
debug
code
analysis
escalate
```

## Configure Models

```python
from modelflow import Controller, ModelRoute

router = Controller(
    routes={
        "debug": ModelRoute("debug", model="gpt-4.1", mode="coding"),
        "code": ModelRoute("code", model="gpt-4.1", mode="coding"),
        "analysis": ModelRoute("analysis", model="o3", mode="reasoning"),
        "escalate": ModelRoute("escalate", model="gpt-4.1", mode="agentic"),
    },
    threshold=0.6,
)

router.set_model("code", "your-code-model")
```

## Thresholds And Fallbacks

The threshold controls how confident the classifier must be before ModelFlow accepts its predicted route.

```python
router = Controller(threshold=0.7, fallback_output_type="analysis")
router.set_threshold(0.8)
```

If confidence is below the threshold, `decision.predicted_output_type` keeps the classifier label and `decision.output_type` becomes the fallback route.

## Pipeline Integration

Use `register_handler()` to plug ModelFlow into your own LLM calls. A handler receives the original prompt and the selected `RouteDecision`.

```python
from modelflow import Controller

router = Controller()

def call_llm(prompt, route):
    return {
        "model": route.model,
        "messages": [{"role": "user", "content": prompt}],
    }

router.register_handler("code", call_llm)
result = router.run("Write a Python parser")
```

If no handler is registered for the selected output type, `run()` returns the `RouteDecision` directly.

## CLI

```bash
modelflow "Debug this traceback"
modelflow --file example_prompt.txt --threshold 0.7
python -m modelflow.cli "Refactor this Python module"
```

## Example

Run the standalone example from the repository root:

```bash
python examples/basic_routing.py
```

## C++ Classifier

The `modelflow/classifier` directory contains an experimental C++ feature extraction and classifier implementation. The Python package does not require the C++ target.
