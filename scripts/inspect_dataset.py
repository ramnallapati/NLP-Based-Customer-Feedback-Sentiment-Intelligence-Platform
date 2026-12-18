
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.collection.dataset_loader import DatasetLoader


def inspect_dataset(file_path: str) -> None:
    loader = DatasetLoader()

    dataframe = loader.load(file_path)

    print("\n" + "=" * 65)
    print("CUSTOMER FEEDBACK DATASET INSPECTION")
    print("=" * 65)

    print(f"\nDataset: {file_path}")
    print(f"Total records: {len(dataframe):,}")
    print(f"Total columns: {len(dataframe.columns)}")

    print("\nColumn names:")
    for column in dataframe.columns:
        print(f"  - {column}")

    print("\nData types:")
    print(dataframe.dtypes.to_string())

    print("\nMissing values:")
    print(dataframe.isna().sum().to_string())

    print("\nDataset sample:")

    preview = dataframe.head(5).copy()

    if "review_text" in preview.columns:
        preview["review_text"] = (
            preview["review_text"]
            .astype("string")
            .str.slice(0, 120)
        )

    print(preview.to_string(index=False))

    print("\n" + "=" * 65)
    print("INSPECTION COMPLETED")
    print("=" * 65)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a customer feedback dataset."
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Path to CSV, Excel, JSON or JSONL dataset.",
    )

    args = parser.parse_args()

    inspect_dataset(args.file)


if __name__ == "__main__":
    main()
