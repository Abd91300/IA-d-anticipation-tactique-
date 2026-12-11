"""Modèles de comparaison simples. Chacun renvoie une matrice de probabilités (n, n_classes)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .dataset import feature_columns


class Frequency:
    """Fréquences empiriques de la cible, sans contexte."""

    def __init__(self, n_classes: int, alpha: float = 1.0):
        self.n_classes, self.alpha = n_classes, alpha

    def fit(self, train: pd.DataFrame, seed: int = 0) -> "Frequency":
        counts = np.bincount(train.y, minlength=self.n_classes).astype(float)
        self.p_ = (counts + self.alpha / self.n_classes) / (counts.sum() + self.alpha)
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        return np.tile(self.p_, (len(test), 1))


class Markov:
    """Chaîne de Markov d'ordre 1 : état = (classe de l'action précédente, même équipe ou non).

    Repli vers les fréquences marginales quand l'état est peu observé (lissage additif).
    """

    def __init__(self, n_classes: int, alpha: float = 5.0):
        self.n_classes, self.alpha = n_classes, alpha

    def _state(self, df: pd.DataFrame) -> np.ndarray:
        prev = df.type_id_1.to_numpy(dtype=int) * config.N_ZONES + df.zone_1.to_numpy(dtype=int)
        return prev * 2 + df.same_team_1.to_numpy(dtype=int)

    def fit(self, train: pd.DataFrame, seed: int = 0) -> "Markov":
        self.marginal_ = Frequency(self.n_classes).fit(train).p_
        n_states = self.n_classes * 2
        counts = np.zeros((n_states, self.n_classes))
        np.add.at(counts, (self._state(train), train.y.to_numpy()), 1.0)
        totals = counts.sum(axis=1, keepdims=True)
        self.p_ = (counts + self.alpha * self.marginal_) / (totals + self.alpha)
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        return self.p_[self._state(test)]


class GradientBoosting:
    """LightGBM multiclasse sur les variables des `HISTORY` dernières actions."""

    def __init__(self, n_classes: int, n_estimators: int = 100, floor: float = 1e-3):
        self.n_classes, self.n_estimators, self.floor = n_classes, n_estimators, floor

    def fit(self, train: pd.DataFrame, seed: int = 0) -> "GradientBoosting":
        import lightgbm as lgb

        self.columns_ = feature_columns(train)
        self.classes_, y = np.unique(train.y, return_inverse=True)
        self.model_ = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=50,
            reg_lambda=5.0,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ).fit(train[self.columns_], y)
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        proba = np.zeros((len(test), self.n_classes))
        proba[:, self.classes_] = self.model_.predict_proba(test[self.columns_])
        # Plancher uniforme : une classe absente de l'entraînement ne doit pas valoir zéro.
        return (1 - self.floor) * proba + self.floor / self.n_classes


MODELS = {"frequences": Frequency, "markov": Markov, "gradient_boosting": GradientBoosting}
