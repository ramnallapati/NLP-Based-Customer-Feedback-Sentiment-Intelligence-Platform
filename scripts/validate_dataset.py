
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import yaml

from src.data.collection.dataset_loader import DatasetLoader
from src.data.validation.dataset_validator import DatasetValidator


def validate_dataset(file_path: str) -> None:
    loader = DatasetLoader()

    dataframe = loader.load(file_path)

    config_path = PROJECT_ROOT / "configs" / "data_config.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    rules = config["validation"]

    validator = DatasetValidator(
        minimum_text_length=rules["minimum_text_length"],
        maximum_text_length=rules["maximum_text_length"],
        rating_min=rules["rating_min"],
        rating_max=rules["rating_max"],
    )

    valid_data, invalid_data, report = validator.validate(
        dataframe
    )

    processed_dir = PROJECT_ROOT / "data" / "interim"
    rejected_dir = PROJECT_ROOT / "data" / "rejected"
    report_dir = PROJECT_ROOT / "artifacts" / "reports" / "phase3"

    for directory in [processed_dir, rejected_dir, report_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    valid_data.to_csv(
        processed_dir / "valid_feedback.csv",
        index=False,
    )

    invalid_data.to_csv(
        rejected_dir / "rejected_feedback.csv",
        index=False,
    )

    with (
        report_dir / "validation_report.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            report.to_dict(),
            file,
            indent=4,
        )

    print("\nDATASET VALIDATION REPORT")
    print("=" * 50)

    for key, value in report.to_dict().items():
        print(f"{key}: {value}")

    print("\nSaved files:")
    print(processed_dir / "valid_feedback.csv")
    print(rejected_dir / "rejected_feedback.csv")
    print(report_dir / "validation_report.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate customer feedback records."
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Input dataset path.",
    )

    args = parser.parse_args()

    validate_dataset(args.file)


if __name__ == "__main__":
    main()
