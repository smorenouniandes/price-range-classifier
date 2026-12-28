"""Carga y validación de la configuración del proyecto.

La configuración vive en `config.yaml`, separada del código, para que un cambio
en el comportamiento del sistema (columnas, hiperparámetros, rutas) implique
editar el YAML y no el código. `load_config` valida la coherencia interna y
falla temprano con un mensaje claro si algo no cuadra.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CityCollapse:
    column: str
    keep: list[str]
    other_label: str


@dataclass(frozen=True)
class ModelConfig:
    type: str
    params: dict


@dataclass(frozen=True)
class CVConfig:
    n_splits: int
    scoring: str
    random_state: int


@dataclass(frozen=True)
class PathsConfig:
    raw_data: str
    model_artifact: str


@dataclass(frozen=True)
class Config:
    target: str
    id_column: str
    numeric: list[str]
    categorical: list[str]
    boolean: list[str]
    drop: list[str]
    city_collapse: CityCollapse
    model: ModelConfig
    cv: CVConfig
    paths: PathsConfig
    sanitize_corrupted_decimals: bool = False

    @property
    def feature_columns(self) -> list[str]:
        """Todas las columnas usadas como features (numéricas + categóricas + booleanas)."""
        return [*self.numeric, *self.categorical, *self.boolean]

    @property
    def required_input_columns(self) -> list[str]:
        """Columnas que debe traer el CSV de inferencia: id + todas las features.

        No incluye `target` (la inferencia recibe el esquema sin `priceRange`)
        ni las columnas de `drop` (no se usan)."""
        return [self.id_column, *self.feature_columns]


def _require(mapping: dict, key: str, context: str):
    if key not in mapping:
        raise ValueError(f"config.yaml: falta la clave obligatoria '{key}' en {context}.")
    return mapping[key]


def load_config(path: str | Path = "config.yaml") -> Config:
    """Carga `config.yaml`, construye `Config` y valida su coherencia.

    Lanza `FileNotFoundError` si el archivo no existe y `ValueError` si la
    configuración es incoherente (claves faltantes o features que se solapan
    con `drop`).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    numeric = list(_require(raw, "features", "config")["numeric"])
    categorical = list(raw["features"]["categorical"])
    boolean = list(raw["features"]["boolean"])
    drop = list(raw.get("drop", []))

    cc = _require(raw, "city_collapse", "config")
    model = _require(raw, "model", "config")
    cv = _require(raw, "cv", "config")
    paths = _require(raw, "paths", "config")

    config = Config(
        target=_require(raw, "target", "config"),
        id_column=_require(raw, "id_column", "config"),
        numeric=numeric,
        categorical=categorical,
        boolean=boolean,
        drop=drop,
        city_collapse=CityCollapse(
            column=_require(cc, "column", "city_collapse"),
            keep=list(_require(cc, "keep", "city_collapse")),
            other_label=_require(cc, "other_label", "city_collapse"),
        ),
        model=ModelConfig(
            type=_require(model, "type", "model"),
            params=dict(_require(model, "params", "model")),
        ),
        cv=CVConfig(
            n_splits=int(_require(cv, "n_splits", "cv")),
            scoring=_require(cv, "scoring", "cv"),
            random_state=int(cv.get("random_state", 42)),
        ),
        paths=PathsConfig(
            raw_data=_require(paths, "raw_data", "paths"),
            model_artifact=_require(paths, "model_artifact", "paths"),
        ),
        sanitize_corrupted_decimals=bool(raw.get("sanitize_corrupted_decimals", False)),
    )

    _validate(config)
    return config


def _validate(config: Config) -> None:
    """Chequeos de coherencia interna de la configuración."""
    features = config.feature_columns

    # 1. Una feature no puede estar también en `drop`.
    overlap = sorted(set(features) & set(config.drop))
    if overlap:
        raise ValueError(
            f"config.yaml incoherente: estas columnas están en features y en 'drop' a la vez: {overlap}"
        )

    # 2. No debe haber features duplicadas entre familias.
    seen: set[str] = set()
    dups: set[str] = set()
    for col in features:
        if col in seen:
            dups.add(col)
        seen.add(col)
    if dups:
        raise ValueError(f"config.yaml incoherente: features duplicadas entre familias: {sorted(dups)}")

    # 3. El target no debe aparecer como feature.
    if config.target in features:
        raise ValueError(f"config.yaml incoherente: el target '{config.target}' no puede ser también una feature.")

    # 4. El id no debe aparecer como feature.
    if config.id_column in features:
        raise ValueError(
            f"config.yaml incoherente: el id '{config.id_column}' no puede ser también una feature."
        )

    # 5. La columna de colapso de city debe ser una categórica declarada.
    if config.city_collapse.column not in config.categorical:
        raise ValueError(
            f"config.yaml incoherente: city_collapse.column='{config.city_collapse.column}' "
            "no está en features.categorical."
        )

    # 6. Parámetros mínimos de CV.
    if config.cv.n_splits < 2:
        raise ValueError(f"config.yaml incoherente: cv.n_splits debe ser >= 2, recibido {config.cv.n_splits}.")
