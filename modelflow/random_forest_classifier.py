from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import math
import re

try:
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
except ImportError as exc:  # pragma: no cover
    np = None
    RandomForestClassifier = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass
class NormalizedPromptVector:
    token_count: float = 0.0
    code_block_count: float = 0.0
    has_traceback: float = 0.0
    primary_verb_debug: float = 0.0
    primary_verb_other: float = 0.0
    detected_language: List[float] = field(default_factory=lambda: [0.0] * 10)
    lexical_entropy: float = 0.0
    sim_entropy: float = 0.0
    high_confidence: float = 0.0
    tier3_embedding_ready: float = 0.0
    tier3_embedding_score: float = 0.0

    def to_array(self) -> List[float]:
        return [
            self.token_count,
            self.code_block_count,
            self.has_traceback,
            self.primary_verb_debug,
            self.primary_verb_other,
            *self.detected_language,
            self.lexical_entropy,
            self.sim_entropy,
            self.high_confidence,
            self.tier3_embedding_ready,
            self.tier3_embedding_score,
        ]


@dataclass(frozen=True)
class ClassifierPrediction:
    output_type: str
    confidence: float
    probabilities: dict[str, float]


class RandomForestPromptClassifier:
    def __init__(self) -> None:
        self.model = None
        self.classes_ = ["analysis", "code", "debug", "escalate"]
        if RandomForestClassifier is not None:
            self.model = RandomForestClassifier(n_estimators=200, random_state=42)
            self._fit_demo_model()

    def _fit_demo_model(self) -> None:
        X = np.array(
            [
                [0.08, 0.02, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.35, 0.02, 1, 0],
                [0.12, 0.10, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.28, 0.03, 0, 0],
                [0.70, 0.00, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0.82, 0.31, 0, 1],
                [0.20, 0.00, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0.51, 0.06, 0, 0],
                [0.55, 0.12, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0.75, 0.24, 0, 1],
                [0.92, 0.30, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0.90, 0.40, 0, 1],
            ]
        )
        y = np.array(["debug", "code", "analysis", "code", "analysis", "escalate"])
        if X.shape[1] != len(NormalizedPromptVector().to_array()):
            raise ValueError(
                f"Training feature count {X.shape[1]} does not match normalized vector length {len(NormalizedPromptVector().to_array())}"
            )
        self.model.fit(X, y)

    def predict(self, vector: NormalizedPromptVector) -> str:
        if self.model is None:
            return self.predict_with_confidence(vector).output_type
        return str(self.model.predict(np.array([vector.to_array()]))[0])

    def predict_proba(self, vector: NormalizedPromptVector):
        if self.model is None:
            prediction = self._fallback_prediction(vector)
            return [prediction.probabilities[class_name] for class_name in self.classes_]
        return self.model.predict_proba(np.array([vector.to_array()]))[0]

    def predict_with_confidence(self, vector: NormalizedPromptVector) -> ClassifierPrediction:
        if self.model is None:
            return self._fallback_prediction(vector)

        probabilities = self.predict_proba(vector)
        class_names = [str(name) for name in self.model.classes_]
        scored = dict(zip(class_names, [float(value) for value in probabilities]))
        output_type = max(scored, key=scored.get)
        return ClassifierPrediction(
            output_type=output_type,
            confidence=scored[output_type],
            probabilities=scored,
        )

    def _fallback_prediction(self, vector: NormalizedPromptVector) -> ClassifierPrediction:
        scores = {
            "analysis": 0.35 + vector.lexical_entropy * 0.2,
            "code": 0.20 + vector.code_block_count * 0.8 + max(vector.detected_language) * 0.8,
            "debug": 0.15 + vector.has_traceback * 0.65 + vector.primary_verb_debug * 0.25,
            "escalate": 0.10 + vector.token_count * 0.35 + vector.tier3_embedding_score * 0.25,
        }
        if vector.high_confidence:
            scores["debug"] += 0.5

        total = sum(scores.values())
        probabilities = {key: value / total for key, value in scores.items()}
        output_type = max(probabilities, key=probabilities.get)
        return ClassifierPrediction(
            output_type=output_type,
            confidence=probabilities[output_type],
            probabilities=probabilities,
        )


def extract_normalized_vector(prompt: str) -> NormalizedPromptVector:
    text = prompt.strip()
    tokens = re.findall(r"\S+", text)
    token_count = len(tokens)
    code_block_count = text.count("```") // 2
    lower = text.lower()
    has_traceback = 1.0 if any(k in lower for k in ("traceback", "stack trace", "exception:")) else 0.0
    primary = tokens[0].lower() if tokens else ""
    primary_verb_debug = 1.0 if primary == "debug" else 0.0
    primary_verb_other = 0.0 if not tokens or primary == "debug" else 1.0
    detected_language = [0.0] * 10
    if any(k in lower for k in ("refactor", "implement", "fix", "function", "code", "codebase", "api", "python")):
        detected_language[0] = 1.0
    elif any(k in lower for k in ("def ", "import ", "self")):
        detected_language[1] = 1.0
    elif any(k in lower for k in ("puts ", " end")):
        detected_language[2] = 1.0
    elif any(k in lower for k in ("function ", "const ", "=>")):
        detected_language[3] = 1.0
    elif any(k in lower for k in ("interface ", ": string")):
        detected_language[4] = 1.0
    elif any(k in lower for k in ("#include", "std::", "int main")):
        detected_language[5] = 1.0
    elif any(k in lower for k in ("public static void main", "class ")):
        detected_language[6] = 1.0
    elif any(k in lower for k in ("package main", "fmt.")):
        detected_language[7] = 1.0
    elif any(k in lower for k in ("fn ", "let ")):
        detected_language[8] = 1.0
    elif any(k in lower for k in ("echo ", "chmod")):
        detected_language[9] = 1.0

    counts = {}
    for token in tokens:
        key = token.lower()
        counts[key] = counts.get(key, 0) + 1
    total = max(1, token_count)
    lexical_entropy = 0.0
    for count in counts.values():
        p = count / total
        lexical_entropy -= p * math.log2(p)
    sim_entropy = lexical_entropy / total if token_count else 0.0
    high_confidence = 1.0 if (has_traceback and primary == "debug") else 0.0
    return NormalizedPromptVector(
        token_count=min(1.0, token_count / 256.0),
        code_block_count=min(1.0, code_block_count / 8.0),
        has_traceback=has_traceback,
        primary_verb_debug=primary_verb_debug,
        primary_verb_other=primary_verb_other,
        detected_language=detected_language,
        lexical_entropy=min(1.0, lexical_entropy / 8.0),
        sim_entropy=min(1.0, sim_entropy),
        high_confidence=high_confidence,
        tier3_embedding_ready=0.0,
        tier3_embedding_score=0.0,
    )


def print_prediction(vector: NormalizedPromptVector) -> None:
    classifier = RandomForestPromptClassifier()
    prediction = classifier.predict(vector)
    print(prediction)


if __name__ == "__main__":
    demo = NormalizedPromptVector(
        token_count=0.08,
        code_block_count=0.02,
        has_traceback=1.0,
        primary_verb_debug=1.0,
        primary_verb_other=0.0,
        detected_language=[1.0] + [0.0] * 9,
        lexical_entropy=0.35,
        sim_entropy=0.02,
        high_confidence=1.0,
        tier3_embedding_ready=0.0,
        tier3_embedding_score=0.0,
    )
    print_prediction(demo)
