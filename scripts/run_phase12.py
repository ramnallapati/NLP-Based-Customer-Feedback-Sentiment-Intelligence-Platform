
"""Run Phase 12 analysis pipeline."""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.phase12_pipeline import Phase12Pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Run Phase 12 error and data quality analysis."
    )

    parser.add_argument(
        "--config",
        default="configs/phase12_analysis.yaml",
        help="Path to Phase 12 YAML configuration.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    pipeline = Phase12Pipeline(args.config)
    summary = pipeline.run()

    print("\nPHASE 12 COMPLETED")
    print("------------------")
    print(f"Report directory: {pipeline.output_dir}")
    print(
        f"Phase 10 training rows: "
        f"{summary['input_data']['phase10_training_rows']}"
    )
    print(
        f"Analysis sections: "
        f"{list(summary['analyses'].keys())}"
    )


if __name__ == "__main__":
    main()
