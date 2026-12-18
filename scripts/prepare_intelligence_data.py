
"""Create a CSV template for emotion and topic annotation."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.intelligence.pipeline import IntelligencePipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Phase 10 annotation data."
    )

    parser.add_argument(
        "--config",
        default="configs/intelligence_config.yaml",
    )

    args = parser.parse_args()

    pipeline = IntelligencePipeline(args.config)

    output_path = pipeline.prepare_annotation_template()

    print("\nPhase 10 annotation template created successfully!")
    print(f"Output file: {output_path}")
    print("\nNext steps:")
    print("1. Open the generated CSV.")
    print("2. Fill emotion_label.")
    print("3. Fill topic_label.")
    print("4. Save the CSV before training.")


if __name__ == "__main__":
    main()
