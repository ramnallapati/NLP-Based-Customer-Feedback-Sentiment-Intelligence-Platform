
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.optimization.data_loader import Phase9DataLoader
from src.optimization.hyperparameter_optimizer import (
    AdvancedHyperparameterOptimizer,
)
from src.optimization.ensemble_builder import EnsembleBuilder
from src.optimization.model_comparator import ModelComparator
from src.optimization.error_analyzer import SentimentErrorAnalyzer
from src.optimization.shap_explainer import SHAPExplainer
from src.optimization.lime_explainer import LIMEExplainer

class OptimizationPipeline:
    """Orchestrate Phase 9 optimization and explainability."""

    def __init__(
        self,
        config_path="configs/optimization_config.yaml",
    ):
        self.project_root = Path(__file__).resolve().parents[2]

        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = self.project_root / config_path

        with config_path.open("r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.settings = self.config["phase9"]

        self.model_dir = (
            self.project_root / self.settings["output"]["model_dir"]
        )
        self.report_dir = (
            self.project_root / self.settings["output"]["report_dir"]
        )

        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.loader = Phase9DataLoader(
            self.project_root,
            self.config,
        )

    @staticmethod
    def _save_json(path, content):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(content, file, indent=4, default=str)

    def run(self):
        print("\n[1/7] Loading Phase 6 artifacts...")

        data = self.loader.load()

        X_train = data["X_train"]
        X_validation = data["X_validation"]
        X_test = data["X_test"]

        y_train = data["y_train"]
        y_validation = data["y_validation"]
        y_test = data["y_test"]

        vectorizer = data["vectorizer"]

        print(f"Training samples: {X_train.shape[0]}")
        print(f"Validation samples: {X_validation.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")
        print(f"TF-IDF features: {X_train.shape[1]}")

        if X_train.shape[1] == 0:
            raise ValueError("Training matrix contains no TF-IDF features.")

        optimization_config = self.settings["optimization"]
        optimized_models = {}
        optimization_results = {}

        print("\n[2/7] Optimizing traditional ML models...")

        optimizer = AdvancedHyperparameterOptimizer(
            random_state=self.settings["random_state"],
            cv_folds=optimization_config["cv_folds"],
            n_iter=optimization_config["n_iter"],
            scoring=optimization_config["scoring"],
        )

        if optimization_config["enabled"]:
            for model_name in optimization_config["tune_models"]:
                print(f"Optimizing: {model_name}")

                model, result = optimizer.optimize(
                    model_name,
                    X_train,
                    y_train,
                )

                optimized_models[model_name] = model
                optimization_results[model_name] = result

        self._save_json(
            self.report_dir / "optimization_results.json",
            optimization_results,
        )

        print("\n[3/7] Training optimized individual models...")

        candidates = {}

        for name, model in optimized_models.items():
            model.fit(X_train, y_train)
            candidates[name] = model

            joblib.dump(
                model,
                self.model_dir / f"{name}.joblib",
            )

        if self.settings["ensemble"]["enabled"]:
            print("\nBuilding soft-voting ensemble...")

            ensemble = EnsembleBuilder.build(
                self.config,
                optimized_models,
                random_state=self.settings["random_state"],
            )

            ensemble.fit(X_train, y_train)
            candidates["soft_voting_ensemble"] = ensemble

            joblib.dump(
                ensemble,
                self.model_dir / "soft_voting_ensemble.joblib",
            )

        if not candidates:
            raise ValueError(
                "No models were trained. Enable optimization or ensemble."
            )

        print("\n[4/7] Comparing models on validation data...")

        validation_results = {}

        for name, model in candidates.items():
            validation_results[name] = ModelComparator.evaluate(
                model,
                X_validation,
                y_validation,
            )

        comparison = ModelComparator.create_comparison(
            validation_results
        )

        comparison.to_csv(
            self.report_dir / "validation_model_comparison.csv"
        )

        best_model_name = str(comparison.index[0])
        best_model = candidates[best_model_name]

        joblib.dump(
            best_model,
            self.model_dir / "best_model.joblib",
        )

        self._save_json(
            self.report_dir / "best_model.json",
            {
                "model_name": best_model_name,
                "selection_metric": "validation_f1_macro",
                "validation_metrics": validation_results[
                    best_model_name
                ],
            },
        )

        print(f"Best validation model: {best_model_name}")

        print("\n[5/7] Final evaluation on test data...")

        test_metrics = ModelComparator.evaluate(
            best_model,
            X_test,
            y_test,
        )

        test_predictions = best_model.predict(X_test)

        self._save_json(
            self.report_dir / "final_test_metrics.json",
            test_metrics,
        )

        pd.DataFrame({
            "actual_sentiment": y_test.reset_index(drop=True),
            "predicted_sentiment": test_predictions,
            "correct_prediction": (
                y_test.reset_index(drop=True)
                == pd.Series(test_predictions)
            ),
        }).to_csv(
            self.report_dir / "test_predictions.csv",
            index=False,
        )

        print("\n[6/7] Running error analysis...")

        error_summary = SentimentErrorAnalyzer.analyze(
            dataframe=data["test_df"],
            y_true=y_test.tolist(),
            y_pred=test_predictions.tolist(),
            text_column=data["text_column"],
            output_dir=self.report_dir / "error_analysis",
            max_examples_per_class=self.settings[
                "error_analysis"
            ]["max_examples_per_class"],
        )

        self._save_json(
            self.report_dir / "error_summary.json",
            error_summary,
        )

        print("\n[7/7] Running explainability...")

        explain_config = self.settings["explainability"]

        # SHAP: explain the optimized Logistic Regression model
        # when it was trained. This is a separate model explanation,
        # not an explanation of the ensemble's exact prediction.
        if (
            explain_config["shap"]["enabled"]
            and "logistic_regression" in candidates
        ):
            try:
                shap_explainer = SHAPExplainer(
                    model=candidates["logistic_regression"],
                    vectorizer=vectorizer,
                    background_samples=explain_config[
                        "shap"
                    ]["background_samples"],
                    explain_samples=explain_config[
                        "shap"
                    ]["explain_samples"],
                    max_display=explain_config[
                        "shap"
                    ]["max_display"],
                    random_state=self.settings["random_state"],
                )

                shap_result = shap_explainer.explain(
                    X_train,
                    X_test,
                    self.report_dir / "shap",
                )

                self._save_json(
                    self.report_dir / "shap" / "shap_summary.json",
                    shap_result,
                )

            except Exception as exc:
                self._save_json(
                    self.report_dir / "shap" / "shap_error.json",
                    {"error": str(exc)},
                )
                print(f"SHAP explanation skipped: {exc}")

        else:
            print(
                "SHAP skipped: enable it and train Logistic Regression."
            )

        # LIME explains the selected best model.
        if explain_config["lime"]["enabled"]:
            try:
                class_names = [
                    str(label)
                    for label in best_model.classes_
                ]

                lime_explainer = LIMEExplainer(
                    model=best_model,
                    vectorizer=vectorizer,
                    class_names=class_names,
                    num_samples=explain_config[
                        "lime"
                    ]["num_samples"],
                    num_features=explain_config[
                        "lime"
                    ]["num_features"],
                    random_state=self.settings["random_state"],
                )

                test_texts = data["test_df"][
                    data["text_column"]
                ].fillna("").astype(str).tolist()

                if test_texts:
                    index = explain_config["lime"]["explain_index"]

                    if index < 0 or index >= len(test_texts):
                        raise IndexError(
                            "LIME explain_index is outside the test dataset."
                        )

                    lime_result = lime_explainer.explain(
                        test_texts[index],
                        self.report_dir / "lime" / "explanation.html",
                    )

                    self._save_json(
                        self.report_dir / "lime" / "explanation.json",
                        lime_result,
                    )

            except Exception as exc:
                self._save_json(
                    self.report_dir / "lime" / "lime_error.json",
                    {"error": str(exc)},
                )
                print(f"LIME explanation skipped: {exc}")

        print("\n========== PHASE 9 RESULTS ==========")
        print(f"Best model: {best_model_name}")

        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")

        print("\nPhase 9 completed.")

        return {
            "best_model": best_model_name,
            "validation_results": validation_results,
            "test_results": test_metrics,
            "error_summary": error_summary,
        }