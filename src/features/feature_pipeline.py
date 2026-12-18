
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import yaml
import joblib
from scipy.sparse import save_npz

from src.features.text_features import TextFeatureExtractor
from src.features.metadata_features import MetadataFeatureExtractor
from src.features.label_generator import SentimentLabelGenerator
from src.features.data_splitter import DatasetSplitter
from src.features.tfidf_features import TfidfFeatureExtractor

from src.analysis.dataset_analyzer import DatasetAnalyzer
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.analysis.visualization import EDAVisualizer
from src.analysis.eda_report import EDAReport


logger = logging.getLogger(__name__)


class FeatureEngineeringPipeline:
    """Runs Phase 6 EDA and feature engineering."""

    def __init__(
        self,
        config_path: str = "configs/feature_config.yaml",
    ):
        self.project_root = Path(__file__).resolve().parents[2]

        path = Path(config_path)

        if not path.is_absolute():
            path = self.project_root / path

        with path.open("r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.phase_config = self.config["phase6"]
        self.input_config = self.config["input"]
        self.output_config = self.config["output"]

        self.text_extractor = TextFeatureExtractor(
            self.config.get("text_features", {})
        )

        self.metadata_extractor = MetadataFeatureExtractor()

        self.label_generator = SentimentLabelGenerator(
            self.config["labels"]
        )

        self.splitter = DatasetSplitter({
            **self.config["split"],
            "random_state": self.phase_config["random_state"],
        })

        self.dataset_analyzer = DatasetAnalyzer()
        self.sentiment_analyzer = SentimentAnalyzer()

        self.tfidf_extractor = TfidfFeatureExtractor(
            self.config["tfidf"]
        )

    def _resolve(self, directory: str) -> Path:
        path = Path(directory)

        if not path.is_absolute():
            path = self.project_root / path

        return path

    def run(
        self,
        input_path: str | Path,
    ) -> dict:
        input_file = Path(input_path)

        if not input_file.is_absolute():
            input_file = self.project_root / input_file

        if not input_file.exists() or not input_file.is_file():
            raise FileNotFoundError(
                f"Input dataset not found: {input_file}"
            )

        if input_file.suffix.lower() != ".csv":
            raise ValueError("Phase 6 currently accepts CSV input.")

        dataframe = pd.read_csv(input_file)

        text_column = self.input_config["text_column"]

        if text_column not in dataframe.columns:
            raise ValueError(
                f"Missing configured text column: {text_column}"
            )

        # Step 1: Generate supervised sentiment labels.
        labelled = self.label_generator.transform(
            dataframe,
            sentiment_column=self.input_config["sentiment_column"],
            rating_column=self.input_config["rating_column"],
        )

        # Step 2: Remove rows without labels from supervised modeling.
        labelled = labelled.dropna(
            subset=["sentiment"]
        ).copy()

        if labelled.empty:
            raise ValueError(
                "No labelled records available for supervised modeling."
            )

        # Step 3: Extract text and metadata features.
        featured = self.text_extractor.transform(
            labelled,
            text_column=text_column,
        )

        featured = self.metadata_extractor.transform(
            featured,
            date_column=self.input_config["date_column"],
            rating_column=self.input_config["rating_column"],
        )

        # Transformer input should remain normalized text.
        featured["model_text"] = (
            featured[text_column]
            .fillna("")
            .astype(str)
        )

        featured = featured[
            featured["model_text"].str.strip().ne("")
        ].copy()

        if featured.empty:
            raise ValueError(
                "No non-empty text records remain after filtering."
            )

        # Step 4: Dataset-level EDA.
        dataset_report = self.dataset_analyzer.analyze(
            featured
        )

        sentiment_report = self.sentiment_analyzer.analyze(
            featured
        )

        # Step 5: Split before fitting TF-IDF.
        splits = self.splitter.split(
            featured,
            target_column="sentiment",
        )

        # Step 6: Fit vectorizer on training data only.
        train_matrix = self.tfidf_extractor.fit_transform(
            splits["train"],
            text_column="model_text",
        )

        validation_matrix = self.tfidf_extractor.transform(
            splits["validation"],
            text_column="model_text",
        )

        test_matrix = self.tfidf_extractor.transform(
            splits["test"],
            text_column="model_text",
        )

        # Step 7: Save output artifacts.
        processed_directory = self._resolve(
            self.output_config["processed_directory"]
        )

        artifact_directory = self._resolve(
            self.output_config["artifact_directory"]
        )

        report_directory = self._resolve(
            self.output_config["report_directory"]
        )

        for directory in (
            processed_directory,
            artifact_directory,
            report_directory,
        ):
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

        featured.to_csv(
            processed_directory / "phase6_featured_dataset.csv",
            index=False,
            encoding="utf-8",
        )

        for split_name, split_data in splits.items():
            split_data.to_csv(
                processed_directory / f"{split_name}.csv",
                index=False,
                encoding="utf-8",
            )

        if self.output_config.get("save_tfidf", True):
            save_npz(
                artifact_directory / "train_tfidf.npz",
                train_matrix,
            )

            save_npz(
                artifact_directory / "validation_tfidf.npz",
                validation_matrix,
            )

            save_npz(
                artifact_directory / "test_tfidf.npz",
                test_matrix,
            )

            self.tfidf_extractor.save(
                artifact_directory / "tfidf_vectorizer.joblib"
            )

        if self.output_config.get("save_feature_names", True):
            feature_names = (
                self.tfidf_extractor.get_feature_names()
            )

            (artifact_directory / "tfidf_feature_names.json").write_text(
                json.dumps(feature_names, indent=2),
                encoding="utf-8",
            )

        report_generator = EDAReport(report_directory)

        report_path = report_generator.save(
            dataset_report,
            sentiment_report,
        )

        report_generator.save_distribution(featured)

        if self.output_config.get("save_visualizations", True):
            visualizer = EDAVisualizer(
                report_directory / "charts"
            )
            visualizer.generate(featured)

        summary = {
            "success": True,
            "input_file": str(input_file),
            "total_labelled_records": len(featured),
            "train_records": len(splits["train"]),
            "validation_records": len(splits["validation"]),
            "test_records": len(splits["test"]),
            "tfidf_feature_count": train_matrix.shape[1],
            "sentiment_distribution": sentiment_report[
                "class_distribution"
            ],
            "report_file": str(report_path),
            "processed_directory": str(processed_directory),
            "artifact_directory": str(artifact_directory),
        }

        summary_path = report_directory / "phase6_summary.json"

        summary_path.write_text(
            json.dumps(summary, indent=4, default=str),
            encoding="utf-8",
        )

        logger.info(
            "Phase 6 completed: %s",
            summary,
        )

        return summary
