
"""Orchestrate Phase 10 dataset preparation, training and inference."""

from pathlib import Path
from typing import Any

import yaml

from src.nlp.intelligence.dataset_builder import IntelligenceDatasetBuilder
from src.nlp.intelligence.predictor import IntelligencePredictor
from src.nlp.intelligence.trainer import IntelligenceTrainer


class IntelligencePipeline:
    """Main entry point for Phase 10."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path)

        with self.config_path.open("r", encoding="utf-8") as file:
            self.config: dict[str, Any] = yaml.safe_load(file)

        self.settings = self.config["phase10"]

    def prepare_annotation_template(self) -> Path:
        input_path = Path(self.settings["input"]["source_file"])
        output_path = Path(
            self.settings["annotation"]["output_file"]
        )

        builder = IntelligenceDatasetBuilder(
            text_column=self.settings["input"]["text_column"]
        )

        dataframe = builder.build_template(input_path)
        return builder.save_template(dataframe, output_path)

    def train(self, annotation_file: str | Path | None = None) -> dict[str, Any]:
        selected_file = (
            Path(annotation_file)
            if annotation_file
            else Path(self.settings["annotation"]["output_file"])
        )

        trainer = IntelligenceTrainer(self.config_path)
        return trainer.train(selected_file)

    def load_predictor(self) -> IntelligencePredictor:
        predictor = IntelligencePredictor(
            self.settings["output"]["model_dir"]
        )
        predictor.load_models()
        return predictor
