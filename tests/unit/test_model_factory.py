
from src.models.model_factory import ModelFactory
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier


def test_model_factory_creates_all_enabled_models():
    config = {
        "phase7": {
            "random_state": 42,
            "models": {
                "logistic_regression": {
                    "enabled": True,
                    "max_iter": 1000,
                    "class_weight": "balanced",
                    "C": 1.0,
                },
                "naive_bayes": {
                    "enabled": True,
                    "alpha": 1.0,
                },
                "linear_svm": {
                    "enabled": True,
                    "C": 1.0,
                    "class_weight": "balanced",
                },
                "random_forest": {
                    "enabled": True,
                    "n_estimators": 100,
                    "max_depth": None,
                    "min_samples_split": 2,
                    "class_weight": "balanced",
                    "n_jobs": -1,
                },
            },
        }
    }

    models = ModelFactory.create_models(config)

    assert isinstance(models["logistic_regression"], LogisticRegression)
    assert isinstance(models["naive_bayes"], MultinomialNB)
    assert isinstance(models["linear_svm"], LinearSVC)
    assert isinstance(models["random_forest"], RandomForestClassifier)
