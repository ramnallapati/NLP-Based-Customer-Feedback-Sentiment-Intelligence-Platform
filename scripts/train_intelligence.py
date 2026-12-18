
"""Train Phase 10 emotion and topic classifiers."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.intelligence.pipeline import IntelligencePipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Phase 10 intelligence models."
    )
    parser.add_argument(
        "--config",
        default="configs/intelligence_config.yaml",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Optional path to the completed annotation CSV.",
    )
    args = parser.parse_args()

    pipeline = IntelligencePipeline(args.config)
    results = pipeline.train(args.data)

    for task_name, result in results.items():
        print(f"\n{task_name.upper()} MODEL")
        print(f"Model: {result['model_path']}")
        print(f"Report: {result['report_path']}")
        print(
            json.dumps(
                {
                    "accuracy": result["metrics"]["accuracy"],
                    "macro_f1": result["metrics"]["macro_f1"],
                    "weighted_f1": result["metrics"]["weighted_f1"],
                },
                indent=4,
            )
        )


if __name__ == "__main__":
    main()
