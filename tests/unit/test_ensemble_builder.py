
from sklearn.ensemble import VotingClassifier

from src.optimization.ensemble_builder import EnsembleBuilder

def test_ensemble_builder_creates_soft_voting():
    config = {
        "phase9": {
            "ensemble": {
                "voting": "soft",
                "weights": {
                    "logistic_regression": 2,
                    "naive_bayes": 1,
                    "random_forest": 1,
                },
            }
        }
    }

    ensemble = EnsembleBuilder.build(
        config=config,
        optimized_models={},
        random_state=42,
    )

    assert isinstance(ensemble, VotingClassifier)
    assert ensemble.voting == "soft"
    assert len(ensemble.estimators) == 3