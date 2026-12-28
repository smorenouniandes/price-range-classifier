"""Construcción del preprocesador de features a partir de la configuración.

Todo lo específico del dataset (qué columnas, cómo colapsar `city`) viene de
`config.yaml`; aquí no hay nombres de columnas hardcodeados. El preprocesador
es un `ColumnTransformer` que se integra en el pipeline y se serializa con él,
evitando el training/serving skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .config import Config


class CityCollapser(BaseEstimator, TransformerMixin):
    """Colapsa las categorías raras de una columna categórica.

    Mantiene los valores en `keep` y manda el resto a `other_label`. Es una clase
    a nivel de módulo (no una closure) para que el pipeline sea serializable con
    joblib/pickle.
    """

    def __init__(self, column: str, keep: list[str], other_label: str):
        self.column = column
        self.keep = keep
        self.other_label = other_label

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=[self.column]).copy()
        keep_set = set(self.keep)
        X[self.column] = X[self.column].where(X[self.column].isin(keep_set), self.other_label)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.column], dtype=object)


def build_preprocessor(config: Config) -> ColumnTransformer:
    """Devuelve un `ColumnTransformer` según la configuración.

    - Numéricas: imputación por mediana (robusta a outliers y a nulos puntuales).
    - `city`: colapso austin/otros y One-Hot con `handle_unknown='ignore'`
      (una ciudad no vista en inferencia no rompe).
    - Resto de categóricas: One-Hot con `handle_unknown='ignore'`.
    - Booleanas: imputación por moda y cast a int.
    """
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    city_col = config.city_collapse.column
    other_categorical = [c for c in config.categorical if c != city_col]

    city_pipeline = Pipeline(
        steps=[
            (
                "collapse",
                CityCollapser(
                    city_col,
                    config.city_collapse.keep,
                    config.city_collapse.other_label,
                ),
            ),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    other_cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    boolean_pipeline = Pipeline(
        steps=[
            ("to_int", FunctionTransformer(_bool_to_int, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    transformers = [
        ("numeric", numeric_pipeline, config.numeric),
        ("city", city_pipeline, [city_col]),
    ]
    if other_categorical:
        transformers.append(("categorical", other_cat_pipeline, other_categorical))
    if config.boolean:
        transformers.append(("boolean", boolean_pipeline, config.boolean))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _bool_to_int(X):
    """Convierte valores booleanos (o 'True'/'False') a 0/1, preservando nulos.

    Devuelve float para que un nulo (NaN) sobreviva hasta el imputer posterior.
    """
    arr = np.asarray(X, dtype=object)
    out = np.vectorize(_coerce_bool, otypes=[float])(arr)
    return out


def _coerce_bool(v) -> float:
    if v is None:
        return np.nan
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, float) and np.isnan(v):
        return np.nan
    s = str(v).strip().lower()
    if s in {"nan", "none", ""}:
        return np.nan
    return 1.0 if s in {"true", "1", "yes", "t"} else 0.0
