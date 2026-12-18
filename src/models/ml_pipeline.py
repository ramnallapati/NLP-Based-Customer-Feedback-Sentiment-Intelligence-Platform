
import json
from pathlib import Path

import pandas as pd
import yaml
from scipy.sparse import load_npz

from src.models.model_evaluator import ModelEvaluator
from src.models.model_factory import ModelFactory
from src.models.model_trainer import ModelTrainer
from src.models.hyperparameter_tuner import HyperparameterTuner


class MLPipeline:
    """End-to-end traditional ML sentiment classification pipeline."""

    LABEL_CANDIDATES = [
        "sentiment_label",
        "sentiment",
        "label",
        "target",
    ]

    def __init__(self, config_path="configs/ml_config.yaml"):
        self.project_root = Path(__file__).resolve().parents[2]
        config_file = Path(config_path)

        if not config_file.is_absolute():
            config_file = self.project_root / config_file

        with config_file.open("r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.settings = self.config["phase7"]

        self.data_dir = self.project_root / self.settings["input"]["data_dir"]
        self.feature_dir = (
            self.project_root / self.settings["input"]["feature_dir"]
        )

        self.model_dir = (
            self.project_root / self.settings["output"]["model_dir"]
        )
        self.report_dir = (
            self.project_root / self.settings["output"]["report_dir"]
        )

        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.evaluator = ModelEvaluator()

    def _load_csv(self, filename):
        path = self.data_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        return pd.read_csv(path)

    def _load_matrix(self, filename):
        path = self.feature_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"TF-IDF matrix not found: {path}")

        return load_npz(path)

    def _find_label_column(self, dataframe):
        configured_column = self.settings.get("label_column", "auto")

        if configured_column != "auto":
            if configured_column not in dataframe.columns:
                raise ValueError(
                    f"Configured label column '{configured_column}' "
                    "does not exist in the dataset."
                )
            return configured_column

        for column in self.LABEL_CANDIDATES:
            if column in dataframe.columns:
                return column

        raise ValueError(
            "Could not identify the sentiment label column. "
            f"Available columns: {list(dataframe.columns)}. "
            "Set phase7.label_column in configs/ml_config.yaml."
        )

    @staticmethod
    def _validate_data(name, dataframe, matrix, label_column):
        if len(dataframe) != matrix.shape[0]:
            raise ValueError(
                f"{name}: CSV has {len(dataframe)} rows but TF-IDF "
                f"matrix has {matrix.shape[0]} rows."
            )

        if dataframe[label_column].isna().any():
            raise ValueError(f"{name}: Missing sentiment labels found.")

        if matrix.shape[1] == 0:
            raise ValueError(f"{name}: TF-IDF matrix has no features.")

    def _save_json(self, filename, content):
        path = self.report_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(content, file, indent=4, default=str)

    def run(self):
        input_config = self.settings["input"]
        feature_config = self.settings["features"]

        train_df = self._load_csv(input_config["train_file"])
        validation_df = self._load_csv(input_config["validation_file"])
        test_df = self._load_csv(input_config["test_file"])

        X_train = self._load_matrix(feature_config["train_matrix"])
        X_validation = self._load_matrix(
            feature_config["validation_matrix"]
        )
        X_test = self._load_matrix(feature_config["test_matrix"])

        label_column = self._find_label_column(train_df)

        for name, dataframe, matrix in [
            ("train", train_df, X_train),
            ("validation", validation_df, X_validation),
            ("test", test_df, X_test),
        ]:
            if label_column not in dataframe.columns:
                raise ValueError(
                    f"{name} dataset is missing '{label_column}'."
                )

            self._validate_data(
                name, dataframe, matrix, label_column
            )

        y_train = train_df[label_column].astype(str)
        y_validation = validation_df[label_column].astype(str)
        y_test = test_df[label_column].astype(str)

        if set(y_validation.unique()) - set(y_train.unique()):
            raise ValueError(
                "Validation data contains labels not present in training."
            )

        if set(y_test.unique()) - set(y_train.unique()):
            raise ValueError(
                "Test data contains labels not present in training."
            )

        models = ModelFactory.create_models(self.config)

        trainer = ModelTrainer(
            models=models,
            random_state=self.settings["random_state"],
            cv_folds=self.settings["cv_folds"],
            scoring=self.settings["scoring"],
        )

        print("\n[1/5] Running cross-validation...")
        cv_results = trainer.cross_validate_models(X_train, y_train)
        self._save_json("cross_validation_results.json", cv_results)

        tuning_config = self.settings["tuning"]
        tuning_results = {}
        selected_models = {}

        print("\n[2/5] Tuning and training models...")

        for name, model in models.items():
            final_model = model

            if (
                tuning_config["enabled"]
                and name in tuning_config["models"]
            ):
                tuner = HyperparameterTuner(
                    random_state=self.settings["random_state"],
                    cv_folds=tuning_config["cv_folds"],
                    n_iter=tuning_config["n_iter"],
                    scoring=self.settings["scoring"],
                )

                final_model, tuning_result = tuner.tune(
                    name, model, X_train, y_train
                )

                if tuning_result:
                    tuning_results[name] = tuning_result

            final_model.fit(X_train, y_train)
            selected_models[name] = final_model

        self._save_json("hyperparameter_results.json", tuning_results)

        print("\n[3/5] Saving trained models...")
        trainer.save_models(selected_models, self.model_dir)

        print("\n[4/5] Evaluating validation performance...")
        validation_results = {}

        for name, model in selected_models.items():
            result = self.evaluator.evaluate_model(
                model, X_validation, y_validation
            )

            validation_results[name] = {
                key: value
                for key, value in result.items()
                if key != "predictions"
            }

        comparison = pd.DataFrame(validation_results).T
        comparison.index.name = "model"
        comparison = comparison.sort_values(
            "f1_macro", ascending=False
        )

        comparison.to_csv(
            self.report_dir / "validation_model_comparison.csv"
        )

        best_model_name = str(comparison.index[0])
        best_model = selected_models[best_model_name]

        self._save_json(
            "best_model.json",
            {
                "model_name": best_model_name,
                "selection_metric": "validation_f1_macro",
                "validation_metrics": validation_results[best_model_name],
            },
        )

        print(f"\nBest validation model: {best_model_name}")

        print("\n[5/5] Evaluating selected model on test data...")
        test_result = self.evaluator.evaluate_model(
            best_model, X_test, y_test
        )

        test_predictions = test_result.pop("predictions")

        self._save_json("final_test_metrics.json", test_result)

        if self.settings["output"]["save_classification_report"]:
            self.evaluator.save_classification_report(
                y_test,
                test_predictions,
                self.report_dir / "classification_report.json",
            )

        if self.settings["output"]["save_confusion_matrix"]:
            labels = sorted(y_train.unique())

            self.evaluator.save_confusion_matrix(
                y_test,
                test_predictions,
                labels,
                self.report_dir / "confusion_matrix.png",
                best_model_name,
            )

        if self.settings["output"]["save_predictions"]:
            self.evaluator.save_predictions(
                y_test,
                test_predictions,
                self.report_dir / "test_predictions.csv",
            )

        if self.settings["output"]["save_comparison"]:
            comparison.to_csv(
                self.report_dir / "model_comparison.csv"
            )

        print("\n========== PHASE 7 RESULTS ==========")
        print(f"Best model: {best_model_name}")

        for metric, value in test_result.items():
            print(f"{metric}: {value:.4f}")

        print("\nPhase 7 completed successfully.")

        return {
            "best_model": best_model_name,
            "validation_results": validation_results,
            "test_results": test_result,
        }
