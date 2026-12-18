
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.ml_pipeline import MLPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Run Phase 7 traditional ML sentiment classification"
    )

    parser.add_argument(
        "--config",
        default="configs/ml_config.yaml",
        help="Path to Phase 7 configuration file",
    )

    args = parser.parse_args()

    pipeline = MLPipeline(config_path=args.config)
    pipeline.run()


if __name__ == "__main__":
    main()
