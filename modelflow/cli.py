from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from modelflow.controller import Controller


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a prompt and choose an LLM route")
    parser.add_argument("prompt", nargs="?", help="Prompt text to classify")
    parser.add_argument("--file", "-f", type=Path, help="Read prompt text from a file")
    parser.add_argument("--threshold", "-t", type=float, default=0.5, help="Minimum confidence before using fallback route")
    parser.add_argument("--fallback", default="analysis", help="Output type to use below the threshold")
    args = parser.parse_args()

    if args.file is None and args.prompt is None:
        parser.error("provide prompt text or --file")

    prompt = args.file.read_text(encoding="utf-8") if args.file else args.prompt
    controller = Controller(threshold=args.threshold, fallback_output_type=args.fallback)
    decision = controller.classify(prompt or "")
    print(json.dumps(asdict(decision), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
