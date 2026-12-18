
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

class EnsembleBuilder:
    """Build and train a probability-based voting ensemble."""

    @staticmethod
    def build(config, optimized_models, random_state=42):
        weights_config = config["phase9"]["ensemble"]["weights"]

        default_models = {
            "logistic_regression": LogisticRegression(
                max_iter=2000,
                random_state=random_state,
            ),
            "naive_bayes": MultinomialNB(),
            "random_forest": RandomForestClassifier(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1,
            ),
        }

        estimators = []

        for name, default_model in default_models.items():
            model = optimized_models.get(name, default_model)

            estimators.append((name, model))

        weights = [
            weights_config.get(name, 1)
            for name, _ in estimators
        ]

        return VotingClassifier(
            estimators=estimators,
            voting=config["phase9"]["ensemble"]["voting"],
            weights=weights,
            n_jobs=-1,
        )