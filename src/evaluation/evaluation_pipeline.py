
"""Run Phase 11 model evaluation, comparison and selection."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.evaluation.bootstrap import BootstrapEvaluator
from src.evaluation.data_loader import EvaluationDataLoader
from src.evaluation.error_analyzer import EvaluationErrorAnalyzer
from src.evaluation.metrics import ClassificationMetrics
from src.evaluation.model_selector import ModelSelector


class EvaluationPipeline:
    """Evaluate candidate models independently for each NLP task."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration not found: {self.config_path}"
            )

        with self.config_path.open("r", encoding="utf-8") as file:
            self.config: dict[str, Any] = yaml.safe_load(file)

        self.settings = self.config["phase11"]
        self.output_dir = Path(
            self.settings["output"]["report_dir"]
        )

        self.loader = EvaluationDataLoader(self.config)
        selection = self.settings["selection"]

        self.selector = ModelSelector(
            metric=selection["metric"],
            higher_is_better=bool(
                selection["higher_is_better"]
            ),
        )

    @staticmethod
    def _validate_same_test_records(
        candidates: list[dict[str, Any]],
    ) -> None:
        """Ensure models for the same task use identical test records."""
        by_task: dict[str, list[dict[str, Any]]] = {}

        for candidate in candidates:
            by_task.setdefault(candidate["task"], []).append(candidate)

        for task, task_candidates in by_task.items():
            reference = task_candidates[0]["test"].sort_values(
                "sample_id"
            ).reset_index(drop=True)

            for candidate in task_candidates[1:]:
                current = candidate["test"].sort_values(
                    "sample_id"
                ).reset_index(drop=True)

                if not reference["sample_id"].equals(
                    current["sample_id"]
                ):
                    raise ValueError(
                        f"Test sample IDs differ for task '{task}'. "
                        f"Cannot fairly compare "
                        f"'{task_candidates[0]['model_name']}' and "
                        f"'{candidate['model_name']}'."
                    )

                if not reference["y_true"].equals(current["y_true"]):
                    raise ValueError(
                        f"Ground-truth labels differ for task '{task}'."
                    )

    def _evaluate_dataframe(
        self,
        dataframe: pd.DataFrame,
        task: str,
        model_name: str,
        split: str,
    ) -> dict[str, Any]:
        metrics = ClassificationMetrics.calculate(
            dataframe["y_true"].tolist(),
            dataframe["y_pred"].tolist(),
        )

        result: dict[str, Any] = {
            "task": task,
            "model_name": model_name,
            "split": split,
            "metrics": metrics,
        }

        if "confidence" in dataframe.columns:
            confidence = dataframe["confidence"]

            # ECE is only meaningful when every row has confidence.
            if confidence.notna().all():
                result["metrics"]["expected_calibration_error"] = (
                    ClassificationMetrics.expected_calibration_error(
                        dataframe["y_true"].tolist(),
                        dataframe["y_pred"].tolist(),
                        confidence.astype(float).tolist(),
                    )
                )

        return result

    def run(self) -> dict[str, Any]:
        """Execute validation selection and final test reporting."""
        candidates = self.loader.load_candidates()

        minimum_samples = int(
            self.settings["validation"]["minimum_samples"]
        )

        for candidate in candidates:
            if len(candidate["validation"]) < minimum_samples:
                raise ValueError(
                    f"Validation data for {candidate['model_name']} "
                    f"has {len(candidate['validation'])} rows; "
                    f"minimum is {minimum_samples}."
                )

        if self.settings["validation"]["require_same_test_ids"]:
            self._validate_same_test_records(candidates)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        validation_results: dict[str, list[dict[str, Any]]] = {}
        candidate_lookup: dict[tuple[str, str], dict[str, Any]] = {}

        # Validation is used for model selection.
        for candidate in candidates:
            task = candidate["task"]
            name = candidate["model_name"]

            result = self._evaluate_dataframe(
                candidate["validation"],
                task,
                name,
                "validation",
            )

            validation_results.setdefault(task, []).append(result)
            candidate_lookup[(task, name)] = candidate

        selections: dict[str, Any] = {}
        test_results: list[dict[str, Any]] = []

        for task, results in validation_results.items():
            selection = self.selector.select(results)
            selected_name = selection["selected_model"]

            selections[task] = selection
            selected_candidate = candidate_lookup[(task, selected_name)]

            test_dataframe = selected_candidate["test"]

            # Test data is evaluated only after model selection.
            test_result = self._evaluate_dataframe(
                test_dataframe,
                task,
                selected_name,
                "test",
            )

            bootstrap_settings = self.settings["bootstrap"]
            if bootstrap_settings["enabled"]:
                bootstrap = BootstrapEvaluator(
                    iterations=int(
                        bootstrap_settings["iterations"]
                    ),
                    confidence_level=float(
                        bootstrap_settings["confidence_level"]
                    ),
                    random_state=int(
                        self.settings["random_state"]
                    ),
                )

                test_result["metrics"]["macro_f1_bootstrap"] = (
                    bootstrap.macro_f1_interval(
                        test_dataframe["y_true"].tolist(),
                        test_dataframe["y_pred"].tolist(),
                    )
                )

            task_dir = self.output_dir / task / selected_name
            task_dir.mkdir(parents=True, exist_ok=True)

            error_files = EvaluationErrorAnalyzer().analyze(
                test_dataframe,
                task_dir / "error_analysis",
            )
            test_result["error_analysis_files"] = error_files

            test_results.append(test_result)

        validation_table = []
        for task, results in validation_results.items():
            for result in results:
                row = {
                    "task": task,
                    "model_name": result["model_name"],
                }
                row.update(result["metrics"])
                row.pop("classification_report", None)
                row.pop("confusion_matrix", None)
                validation_table.append(row)

        pd.DataFrame(validation_table).to_csv(
            self.output_dir / "validation_comparison.csv",
            index=False,
        )

        summary = {
            "selection_metric": self.settings["selection"]["metric"],
            "selections": selections,
            "test_results": test_results,
        }

        with (
            self.output_dir / "phase11_summary.json"
        ).open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=4, default=str)

        return summary
