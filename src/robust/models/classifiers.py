"""Baseline NIDS Classifiers with Train-Only Preprocessing (Task 3.4)."""

from __future__ import annotations

from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
import xgboost as xgb


ModelName = Literal["lr", "rf", "xgb", "lgbm", "mlp"]


def build_classifier(
    model_name: ModelName = "xgb",
    seed: int = 42,
    use_gpu: bool = False,
) -> Any:
    """Instantiate a baseline classifier configured for tabular NIDS flows."""
    if model_name == "lr":
        return Pipeline(
            [
                ("scaler", RobustScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=300,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "xgb":
        return xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "lgbm":
        return lgb.LGBMClassifier(
            n_estimators=200,
            num_leaves=63,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    if model_name == "mlp":
        return Pipeline(
            [
                ("scaler", RobustScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        batch_size=512,
                        max_iter=30,
                        early_stopping=True,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model_name: {model_name}")
