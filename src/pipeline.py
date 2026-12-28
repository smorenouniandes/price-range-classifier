"""Ensamblado del pipeline completo: preprocesamiento + modelo.

El pipeline se serializa entero (preprocesador + clasificador), de modo que la
inferencia reaplica exactamente la misma transformación que el entrenamiento y
no hay training/serving skew.
"""

from __future__ import annotations

from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from .config import Config
from .features import build_preprocessor


def build_estimator(config: Config):
    """Instancia el clasificador según `config.model`."""
    if config.model.type == "lightgbm":
        return LGBMClassifier(**config.model.params)
    raise ValueError(
        f"Tipo de modelo no soportado: '{config.model.type}'. Soportados: lightgbm."
    )


def build_pipeline(config: Config) -> Pipeline:
    """Devuelve un `sklearn.Pipeline` con preprocesador + clasificador."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(config)),
            ("classifier", build_estimator(config)),
        ]
    )
