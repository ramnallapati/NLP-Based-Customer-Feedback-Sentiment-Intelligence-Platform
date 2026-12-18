
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.naive_bayes import MultinomialNB

class AdvancedHyperparameterOptimizer:
    """Optimize traditional ML sentiment classifiers."""

    PARAMETER_DISTRIBUTIONS = {
        "logistic_regression": {
            "C": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            "class_weight": [None, "balanced"],
            "solver": ["lbfgs"],
        },
        "naive_bayes": {
            "alpha": [0.05, 0.1, 0.3, 0.5, 1.0, 2.0],
        },
        "random_forest": {
            "n_estimators": [100, 200, 300, 400],
            "max_depth": [None, 20, 40, 60],
            "min_samples_split": [2, 5, 10],
            "class_weight": [None, "balanced"],
        },
    }

    MODEL_FACTORIES = {
        "logistic_regression": lambda seed: LogisticRegression(
            max_iter=2000,
            random_state=seed,
        ),
        "naive_bayes": lambda seed: MultinomialNB(),
        "random_forest": lambda seed: RandomForestClassifier(
            random_state=seed,
            n_jobs=1,
        ),
    }

    def __init__(
        self,
        random_state=42,
        cv_folds=5,
        n_iter=10,
        scoring="f1_macro",
    ):
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.n_iter = n_iter
        self.scoring = scoring

    def optimize(self, model_name, X, y):
        if model_name not in self.MODEL_FACTORIES:
            raise ValueError(f"Unsupported model: {model_name}")

        minimum_count = int(y.value_counts().min())
        if minimum_count < 2:
            raise ValueError(
                "Each class needs at least two training examples "
                "for stratified cross-validation."
            )

        folds = min(self.cv_folds, minimum_count)

        estimator = self.MODEL_FACTORIES[model_name](
            self.random_state
        )

        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=self.PARAMETER_DISTRIBUTIONS[
                model_name
            ],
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
            "best_cv_score": float(search.best_score_),
            "best_cv_std": float(
                search.cv_results_["std_test_score"][
                    search.best_index_
                ]
            ),
        }