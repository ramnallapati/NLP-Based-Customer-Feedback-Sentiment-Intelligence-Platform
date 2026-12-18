
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.pipelines.preprocessing_pipeline import (
    PreprocessingPipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess customer feedback datasets."
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Input CSV file path.",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output CSV path.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    pipeline = PreprocessingPipeline()

    result = pipeline.transform_file(
        input_path=args.file,
        output_path=args.output,
    )

    print(json.dumps(result, indent=4, default=str))


if __name__ == "__main__":
    main()
