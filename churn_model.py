from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"


class CatBoostSklearnClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        iterations: int = 1200,
        depth: int = 6,
        learning_rate: float = 0.05,
        l2_leaf_reg: float = 3.0,
        eval_fraction: float = 0.15,
        early_stopping_rounds: int = 50,
        thread_count: int = -1,
        allow_writing_files: bool = False,
        random_state: int = 42,
        cat_features: list[int] | None = None,
    ) -> None:
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.eval_fraction = eval_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.thread_count = thread_count
        self.allow_writing_files = allow_writing_files
        self.random_state = random_state
        self.cat_features = cat_features

        self._model: CatBoostClassifier | None = None

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self._model = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            random_state=self.random_state,
            loss_function="Logloss",
            eval_metric="AUC",
            thread_count=self.thread_count,
            allow_writing_files=self.allow_writing_files,
            verbose=False,
        )

        # Early stopping to keep CV/tuning runs fast.
        if self.eval_fraction and self.eval_fraction > 0:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X,
                y,
                test_size=float(self.eval_fraction),
                random_state=self.random_state,
                stratify=y,
            )
            self._model.fit(
                X_tr,
                y_tr,
                eval_set=(X_val, y_val),
                use_best_model=True,
                early_stopping_rounds=int(self.early_stopping_rounds),
                cat_features=self.cat_features,
            )
        else:
            self._model.fit(X, y, cat_features=self.cat_features)
        return self

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags

    def predict_proba(self, X):
        if self._model is None:
            raise RuntimeError("Model not fit")
        return self._model.predict_proba(X)

    def predict(self, X):
        if self._model is None:
            raise RuntimeError("Model not fit")
        return self._model.predict(X).astype(int)


def _onehot(dense: bool) -> OneHotEncoder:
    # sklearn >= 1.2 uses sparse_output; 1.8 is installed in this environment.
    return OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)


def _cat_feature_indices(X: pd.DataFrame) -> list[int]:
    # CatBoost expects indices of categorical features (0-based) when given a matrix.
    return [i for i, col in enumerate(X.columns) if X[col].dtype == "object"]


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    y = (df[TARGET_COLUMN].str.lower() == "yes").astype(int)
    X = df.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore")
    # Prevent target leakage if a derived label column exists in the dataset.
    if "churn_label" in X.columns:
        X = X.drop(columns=["churn_label"])
    return X, y


def build_pipeline(X: pd.DataFrame, model_name: str, random_state: int) -> Pipeline:
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    # Tree models require dense input; logistic regression works well with sparse.
    dense = model_name in {"hgb", "rf", "et", "xgb"}

    # CatBoost can consume raw categoricals directly; skip one-hot.
    if model_name == "cat":
        model = CatBoostSklearnClassifier(random_state=random_state)
        return Pipeline(steps=[("model", model)])

    if model_name == "logreg":
        categorical = Pipeline(steps=[("onehot", _onehot(dense=False))])
        numeric = Pipeline(steps=[("scaler", StandardScaler())])
    else:
        categorical = Pipeline(steps=[("onehot", _onehot(dense=True))])
        numeric = "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical, categorical_cols),
            ("numeric", numeric, numeric_cols),
        ]
    )

    if model_name == "logreg":
        model = LogisticRegression(max_iter=1500, class_weight="balanced")
    elif model_name == "hgb":
        model = HistGradientBoostingClassifier(random_state=random_state)
    elif model_name == "rf":
        model = RandomForestClassifier(
            n_estimators=500,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
    elif model_name == "et":
        model = ExtraTreesClassifier(
            n_estimators=800,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
    elif model_name == "xgb":
        model = XGBClassifier(
            random_state=random_state,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            n_estimators=800,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def find_best_threshold(y_true: pd.Series, proba: np.ndarray) -> Tuple[float, float]:
    # Simple, robust default: optimize F1 over a grid.
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        preds = (proba >= t).astype(int)
        report = classification_report(y_true, preds, output_dict=True, zero_division=0)
        f1 = float(report["1"]["f1-score"]) if "1" in report else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float) -> None:
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    auc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)
    print("Validation ROC-AUC:", round(auc, 4))
    print("Validation PR-AUC (Avg Precision):", round(ap, 4))
    print("Decision threshold:", round(threshold, 4))
    print("\nValidation classification report:\n")
    print(classification_report(y_test, preds, digits=3))


def tune_model(
    pipeline: Pipeline,
    model_name: str,
    random_state: int,
    cv_folds: int,
    n_iter_override: int | None,
) -> RandomizedSearchCV:
    if model_name == "logreg":
        param_distributions: Dict[str, object] = {
            "model__C": np.logspace(-3, 2, 60),
        }
    elif model_name == "hgb":
        param_distributions = {
            "model__learning_rate": np.linspace(0.02, 0.2, 10),
            "model__max_depth": [None, 3, 4, 5, 6, 8, 10],
            "model__max_leaf_nodes": [15, 31, 63, 127, 255],
            "model__min_samples_leaf": [10, 20, 30, 50, 80, 120],
            "model__l2_regularization": np.linspace(0.0, 1.0, 11),
        }
    elif model_name == "rf":
        param_distributions = {
            "model__n_estimators": [300, 500, 800, 1200],
            "model__max_depth": [None, 6, 10, 15, 20, 30],
            "model__min_samples_leaf": [1, 2, 4, 8, 12, 20],
            "model__max_features": ["sqrt", "log2", None],
            "model__class_weight": ["balanced", "balanced_subsample"],
        }
    elif model_name == "et":
        param_distributions = {
            "model__n_estimators": [400, 800, 1200, 1600],
            "model__max_depth": [None, 6, 10, 15, 20, 30],
            "model__min_samples_leaf": [1, 2, 4, 8, 12, 20],
            "model__max_features": ["sqrt", "log2", None],
            "model__class_weight": ["balanced", "balanced_subsample"],
        }
    elif model_name == "xgb":
        param_distributions = {
            "model__n_estimators": [400, 800, 1200],
            "model__learning_rate": [0.02, 0.05, 0.1],
            "model__max_depth": [2, 3, 4, 5, 6],
            "model__min_child_weight": [1, 2, 5, 10],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [0.0, 0.5, 1.0, 2.0],
        }
    elif model_name == "cat":
        param_distributions = {
            # Keep the search space intentionally small; CatBoost fits are heavier than sklearn trees.
            "model__iterations": [600, 900, 1200],
            "model__depth": [4, 6, 8],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__l2_leaf_reg": [1.0, 3.0, 6.0],
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # CatBoost tuning can be very slow with 5-fold CV; prefer smaller defaults.
    default_n_iter = 30 if model_name != "cat" else 10
    n_iter = int(n_iter_override) if n_iter_override is not None else default_n_iter

    default_cv = int(cv_folds)
    if model_name == "cat":
        default_cv = min(default_cv, 3)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=default_cv,
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
    )
    return search


def train_and_predict(
    csv_path: Path,
    output_path: Path,
    model_name: str,
    tune: bool,
    threshold: float,
    optimize_threshold: bool,
    random_state: int,
    cv_folds: int,
    tune_n_iter: int | None,
    cat_eval_fraction: float,
    cat_early_stopping_rounds: int,
    cat_thread_count: int,
) -> None:
    df = load_data(csv_path)
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline(X, model_name=model_name, random_state=random_state)

    # CatBoost needs categorical feature indices to treat strings as categoricals.
    if model_name == "cat":
        pipeline.set_params(model__cat_features=_cat_feature_indices(X))
        pipeline.set_params(
            model__eval_fraction=cat_eval_fraction,
            model__early_stopping_rounds=cat_early_stopping_rounds,
            model__thread_count=cat_thread_count,
            model__allow_writing_files=False,
        )

    if tune:
        search = tune_model(
            pipeline,
            model_name=model_name,
            random_state=random_state,
            cv_folds=cv_folds,
            n_iter_override=tune_n_iter,
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        print("Best CV ROC-AUC:", round(search.best_score_, 4))
        print("Best params:", search.best_params_)
    else:
        pipeline.fit(X_train, y_train)

    if optimize_threshold:
        proba = pipeline.predict_proba(X_test)[:, 1]
        threshold, best_f1 = find_best_threshold(y_test, proba)
        print("Optimized threshold (F1):", round(threshold, 4), "best F1:", round(best_f1, 4))

    evaluate(pipeline, X_test, y_test, threshold=threshold)

    # Fit on all data before producing final predictions.
    pipeline.fit(X, y)
    churn_proba = pipeline.predict_proba(X)[:, 1]
    churn_pred = (churn_proba >= threshold).astype(int)

    output = pd.DataFrame(
        {
            ID_COLUMN: df[ID_COLUMN],
            "churn_probability": churn_proba,
            "churn_prediction": churn_pred,
        }
    )
    output.to_csv(output_path, index=False)
    print(f"\nWrote predictions to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train churn model and emit predictions.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(DATA_FILE),
        help="Path to the churn CSV data (includes label)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("churn_predictions.csv"),
        help="Where to write predictions CSV.",
    )
    parser.add_argument(
        "--model",
        choices=["logreg", "hgb", "rf", "et", "xgb", "cat"],
        default="hgb",
        help="Model to train: logreg (baseline), hgb (boosted trees), rf (random forest), et (extra trees), xgb (XGBoost), cat (CatBoost).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run RandomizedSearchCV (5-fold) to tune hyperparameters for higher ROC-AUC.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="CV folds for tuning (CatBoost will cap this to 3 by default for speed).",
    )
    parser.add_argument(
        "--tune-n-iter",
        type=int,
        default=None,
        help="Number of parameter samples for RandomizedSearchCV (overrides model defaults).",
    )
    parser.add_argument(
        "--cat-eval-fraction",
        type=float,
        default=0.15,
        help="Holdout fraction used inside each CatBoost fit for early stopping (0 disables).",
    )
    parser.add_argument(
        "--cat-early-stopping-rounds",
        type=int,
        default=50,
        help="Early stopping rounds for CatBoost (smaller = faster, but may underfit).",
    )
    parser.add_argument(
        "--cat-thread-count",
        type=int,
        default=-1,
        help="CatBoost CPU threads (-1 uses all cores).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold to convert churn_probability to churn_prediction.",
    )
    parser.add_argument(
        "--optimize-threshold",
        action="store_true",
        help="Optimize threshold on validation set to maximize churn-class F1.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for train/test split and models.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_and_predict(
        csv_path=args.data,
        output_path=args.out,
        model_name=args.model,
        tune=args.tune,
        threshold=args.threshold,
        optimize_threshold=args.optimize_threshold,
        random_state=args.random_state,
        cv_folds=args.cv_folds,
        tune_n_iter=args.tune_n_iter,
        cat_eval_fraction=args.cat_eval_fraction,
        cat_early_stopping_rounds=args.cat_early_stopping_rounds,
        cat_thread_count=args.cat_thread_count,
    )


if __name__ == "__main__":
    main()
