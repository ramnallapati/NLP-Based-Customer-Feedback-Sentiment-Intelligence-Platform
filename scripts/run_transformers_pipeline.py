
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.transformer.transformer_pipeline import (
    TransformerPipeline,
)

def main():
    parser = argparse.ArgumentParser(
        description="Run Phase 8 Transformer sentiment classification"
    )

    parser.add_argument(
        "--config",
        default="configs/transformer_config.yaml",
        help="Path to Transformer configuration",
    )

    args = parser.parse_args()

    pipeline = TransformerPipeline(config_path=args.config)
    pipeline.run()

if __name__ == "__main__":
    main()