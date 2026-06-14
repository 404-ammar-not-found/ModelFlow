from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modelflow import Controller, ModelRoute, RouteDecision


def call_llm_api(prompt: str, route: RouteDecision) -> dict[str, object]:
    """Replace this function with your provider SDK call."""
    return {
        "model": route.model,
        "mode": route.mode,
        "messages": [{"role": "user", "content": prompt}],
    }


router = Controller(
    threshold=0.55,
    routes={
        "debug": ModelRoute("debug", model="gpt-4.1", mode="coding"),
        "code": ModelRoute("code", model="gpt-4.1", mode="coding"),
        "analysis": ModelRoute("analysis", model="o3", mode="reasoning"),
        "escalate": ModelRoute("escalate", model="gpt-4.1", mode="agentic"),
    },
)

router.register_handler("code", call_llm_api)

prompt = "Refactor this Python API client and simplify the error handling."
decision = router.classify(prompt)
result = router.run(prompt)

print(f"Predicted: {decision.predicted_output_type}")
print(f"Selected: {decision.output_type}")
print(f"Model: {decision.model}")
print(f"Confidence: {decision.confidence:.3f}")
print(result)
