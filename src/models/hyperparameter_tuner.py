
from sklearn.model_selection import RandomizedSearchCV


class HyperparameterTuner:
    """Tune selected traditional ML classifiers."""

    PARAMETER_GRIDS = {
        "logistic_regression": {
            "C": [0.01, 0.1, 1.0, 5.0, 10.0],
            "class_weight": [None, "balanced"],
        },
        "naive_bayes": {
            "alpha": [0.1, 0.3, 0.5, 1.0, 2.0],
        },
        "linear_svm": {
            "C": [0.01, 0.1, 1.0, 5.0, 10.0],
            "class_weight": [None, "balanced"],
        },
    }

    def __init__(
        self,
        random_state: int = 42,
        cv_folds: int = 5,
        n_iter: int = 10,
        scoring: str = "f1_macro",
    ):
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.n_iter = n_iter
        self.scoring = scoring

    def tune(self, name, model, X, y):
        if name not in self.PARAMETER_GRIDS:
            return model, None

        minimum_class_count = int(y.value_counts().min())
        if minimum_class_count < 2:
            raise ValueError(
                "At least two training samples per class are required "
                "for hyperparameter tuning."
            )

        folds = min(self.cv_folds, minimum_class_count)

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=self.PARAMETER_GRIDS[name],
            n_iter=self.n_iter,
            scoring=self.scoring,
            cv=folds,
            random_state=self.random_state,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )

        search.fit(X, y)

        return search.best_estimator_, {
            "best_params": search.best_params_,
            "best_score": float(search.best_score_),
        }
