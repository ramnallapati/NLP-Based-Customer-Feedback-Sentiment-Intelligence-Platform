
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_pipeline import FeatureEngineeringPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 6: EDA and feature engineering"
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Phase 5 preprocessed CSV dataset",
    )

    parser.add_argument(
        "--config",
        default="configs/feature_config.yaml",
        help="Feature engineering YAML configuration",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    pipeline = FeatureEngineeringPipeline(
        config_path=args.config
    )

    result = pipeline.run(args.file)

    print(json.dumps(result, indent=4, default=str))


if __name__ == "__main__":
    main()
