
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.optimization_pipeline import OptimizationPipeline

def main():
    parser = argparse.ArgumentParser(
        description="Run Phase 9 advanced ML optimization"
    )

    parser.add_argument(
        "--config",
        default="configs/optimization_config.yaml",
        help="Phase 9 configuration path",
    )

    args = parser.parse_args()

    pipeline = OptimizationPipeline(
        config_path=args.config
    )

    pipeline.run()

if __name__ == "__main__":
    main()