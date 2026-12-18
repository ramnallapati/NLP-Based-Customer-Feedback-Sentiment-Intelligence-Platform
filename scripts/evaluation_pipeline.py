
"""Run Phase 11 model evaluation."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluation_pipeline import EvaluationPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 11 model evaluation."
    )
    parser.add_argument(
        "--config",
        default="configs/phase11_evaluation.yaml",
    )
    args = parser.parse_args()

    pipeline = EvaluationPipeline(args.config)
    results = pipeline.run()

    print("\nPHASE 11 COMPLETED")
    print(json.dumps(results["selections"], indent=4))
    print("\nFinal test metrics:")

    for result in results["test_results"]:
        metrics = result["metrics"]

        print(f"\nTask: {result['task']}")
        print(f"Selected model: {result['model_name']}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")
        print(f"Weighted F1: {metrics['weighted_f1']:.4f}")


if __name__ == "__main__":
    main()
