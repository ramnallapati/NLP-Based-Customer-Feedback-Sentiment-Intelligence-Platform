
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingestion.ingestion_service import IngestionService
from src.data.ingestion.batch_ingestion import BatchIngestion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enterprise customer feedback ingestion"
    )

    parser.add_argument(
        "--file",
        type=str,
        help="Path to a single dataset",
    )

    parser.add_argument(
        "--directory",
        type=str,
        help="Directory containing multiple datasets",
    )

    args = parser.parse_args()

    if bool(args.file) == bool(args.directory):
        parser.error(
            "Provide exactly one of --file or --directory."
        )

    if args.file:
        service = IngestionService()

        result = service.ingest_file(
            args.file,
            source="cli",
        )

    else:
        batch = BatchIngestion()

        result = batch.run(args.directory)

    print(
        json.dumps(
            result,
            indent=4,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
