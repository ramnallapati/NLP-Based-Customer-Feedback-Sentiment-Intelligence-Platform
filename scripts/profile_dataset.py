
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.collection.dataset_loader import DatasetLoader
from src.data.profiling.dataset_profiler import DatasetProfiler


def profile_dataset(
    file_path: str,
    output_directory: str,
) -> None:
    loader = DatasetLoader()

    dataframe = loader.load(file_path)

    profiler = DatasetProfiler(
        output_directory=output_directory,
    )

    report = profiler.profile(dataframe)

    print("\n" + "=" * 65)
    print("CUSTOMER FEEDBACK DATASET PROFILE")
    print("=" * 65)

    overview = report["basic_profile"]["dataset_overview"]

    print(f"Total records: {overview['total_records']:,}")
    print(f"Total columns: {overview['total_columns']}")
    print(f"Memory usage: {overview['memory_usage_mb']} MB")

    print("\nTEXT STATISTICS")

    text_stats = report["text_profile"]

    print(
        "Average character length:",
        text_stats["character_length"]["mean"],
    )

    print(
        "Average word count:",
        text_stats["word_count"]["mean"],
    )

    print("\nSENTIMENT DISTRIBUTION")

    print(
        report["sentiment_distribution"].get(
            "distribution",
            {},
        )
    )

    print("\nRATING PROFILE")

    print(report["rating_profile"])

    print("\nGENERATED CHARTS")

    for chart in report["generated_charts"]:
        print(chart)

    print("\nProfiling completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile a customer feedback dataset."
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Input dataset path.",
    )

    parser.add_argument(
        "--output-dir",
        default="artifacts/reports/phase3",
        help="Directory for profiling outputs.",
    )

    args = parser.parse_args()

    profile_dataset(
        file_path=args.file,
        output_directory=args.output_dir,
    )


if __name__ == "__main__":
    main()
