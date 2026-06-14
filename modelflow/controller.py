from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol

from modelflow.random_forest_classifier import (
    RandomForestPromptClassifier,
    extract_normalized_vector,
)


class PipelineHandler(Protocol):
    def __call__(self, prompt: str, route: "RouteDecision") -> object:
        ...


@dataclass(frozen=True)
class ModelRoute:
    output_type: str
    model: str
    mode: str = "chat"
    reason: str = ""


@dataclass(frozen=True)
class RouteDecision:
    output_type: str
    predicted_output_type: str
    model: str
    mode: str
    confidence: float
    threshold: float
    accepted: bool
    probabilities: dict[str, float]
    reason: str = ""


DEFAULT_MODEL_ROUTES: dict[str, ModelRoute] = {
    "debug": ModelRoute(
        output_type="debug",
        model="gpt-5.4",
        mode="coding",
        reason="Code fixes, traceback analysis, and implementation changes.",
    ),
    "code": ModelRoute(
        output_type="code",
        model="gpt-5.4",
        mode="coding",
        reason="New code, refactors, and programming tasks.",
    ),
    "analysis": ModelRoute(
        output_type="analysis",
        model="gpt-5.4 thinking",
        mode="reasoning",
        reason="Multi-step evaluation, comparisons, and planning.",
    ),
    "escalate": ModelRoute(
        output_type="escalate",
        model="gpt-5.4 pro",
        mode="agentic",
        reason="Longer-horizon tasks or prompts that need stronger execution.",
    ),
}

OUTPUT_TYPE_ALIASES: dict[str, str] = {
    "debugging": "debug",
    "code_generation": "code",
    "reasoning": "analysis",
    "agent": "escalate",
    "agentic": "escalate",
}


class Controller:
    """Classify prompts and route them to models for an LLM pipeline."""

    def __init__(
        self,
        routes: Mapping[str, ModelRoute | str] | None = None,
        *,
        threshold: float = 0.5,
        fallback_output_type: str = "analysis",
        classifier: RandomForestPromptClassifier | None = None,
    ) -> None:
        self.classifier = classifier or RandomForestPromptClassifier()
        self.threshold = 0.0
        self.routes = self._build_routes(routes or DEFAULT_MODEL_ROUTES)
        self.set_threshold(threshold)
        self.fallback_output_type = self._normalize_output_type(fallback_output_type)
        self._resolve_route(self.fallback_output_type)
        self.handlers: dict[str, PipelineHandler] = {}

    def classify(self, prompt: str) -> RouteDecision:
        text = prompt.strip()
        if not text:
            raise ValueError("prompt cannot be empty")

        vector = extract_normalized_vector(text)
        prediction = self.classifier.predict_with_confidence(vector)
        predicted_type = self._normalize_output_type(prediction.output_type)
        accepted = prediction.confidence >= self.threshold
        output_type = predicted_type if accepted else self.fallback_output_type
        route = self._resolve_route(output_type)

        return RouteDecision(
            output_type=route.output_type,
            predicted_output_type=predicted_type,
            model=route.model,
            mode=route.mode,
            confidence=prediction.confidence,
            threshold=self.threshold,
            accepted=accepted,
            probabilities=prediction.probabilities,
            reason=route.reason,
        )

    def read_and_classify(self, path: str | Path) -> RouteDecision:
        return self.classify(Path(path).read_text(encoding="utf-8"))

    def set_threshold(self, threshold: float) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        self.threshold = threshold

    def set_model(self, output_type: str, model: str, *, mode: str | None = None) -> None:
        key = self._normalize_output_type(output_type)
        existing = self._resolve_route(key)
        self.routes[key] = ModelRoute(
            output_type=key,
            model=model,
            mode=mode or existing.mode,
            reason=existing.reason,
        )

    def set_route(self, route: ModelRoute) -> None:
        key = self._normalize_output_type(route.output_type)
        self.routes[key] = ModelRoute(
            output_type=key,
            model=route.model,
            mode=route.mode,
            reason=route.reason,
        )

    def register_handler(self, output_type: str, handler: PipelineHandler) -> None:
        key = self._normalize_output_type(output_type)
        self._resolve_route(key)
        self.handlers[key] = handler

    def run(self, prompt: str) -> object:
        route = self.classify(prompt)
        handler = self.handlers.get(route.output_type)
        if handler is None:
            return route
        return handler(prompt, route)

    def _build_routes(self, routes: Mapping[str, ModelRoute | str]) -> dict[str, ModelRoute]:
        built: dict[str, ModelRoute] = {}
        for output_type, route in routes.items():
            key = self._normalize_output_type(output_type)
            if isinstance(route, ModelRoute):
                built[key] = ModelRoute(
                    output_type=key,
                    model=route.model,
                    mode=route.mode,
                    reason=route.reason,
                )
            else:
                built[key] = ModelRoute(output_type=key, model=route)
        return built

    def _resolve_route(self, output_type: str) -> ModelRoute:
        key = self._normalize_output_type(output_type)
        try:
            return self.routes[key]
        except KeyError as exc:
            raise KeyError(f"Unknown output type: {output_type}") from exc

    @staticmethod
    def _normalize_output_type(output_type: str) -> str:
        key = output_type.strip().lower()
        return OUTPUT_TYPE_ALIASES.get(key, key)
