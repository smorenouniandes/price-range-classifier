"""CLI de entrenamiento: dato crudo -> artefacto en models/.

Hace validación cruzada StratifiedKFold con F1 macro (reporta media ± std),
reentrena el pipeline completo sobre todo el dato y serializa un artefacto que
incluye el pipeline, las clases, un snapshot de la config y versiones de librerías
para trazabilidad.

Uso:
    uv run python -m src.train --data data/challenge_train.csv --out models/model.joblib
"""

from __future__ import annotations

import argparse
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .config import Config, load_config
from .data import load_and_prepare, validate_schema
from .pipeline import build_pipeline


def _library_versions() -> dict:
    import lightgbm
    import pandas as pd

    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def train(config: Config, data_path: str, out_path: str) -> dict:
    """Entrena y serializa el pipeline. Devuelve un resumen de métricas."""
    df = load_and_prepare(data_path, config)

    required = [*config.required_input_columns, config.target]
    validate_schema(df, required)

    X = df[config.feature_columns + [config.id_column]].drop(columns=[config.id_column])
    y = df[config.target]

    pipeline = build_pipeline(config)

    skf = StratifiedKFold(
        n_splits=config.cv.n_splits, shuffle=True, random_state=config.cv.random_state
    )
    scores = cross_val_score(pipeline, X, y, cv=skf, scoring=config.cv.scoring, n_jobs=1)
    cv_mean, cv_std = float(scores.mean()), float(scores.std())

    print(f"CV {config.cv.scoring} por fold: {np.round(scores, 4).tolist()}")
    print(f"CV {config.cv.scoring}: {cv_mean:.4f} ± {cv_std:.4f}")

    # Reentrena sobre todo el dato para el artefacto final.
    pipeline.fit(X, y)

    artifact = {
        "pipeline": pipeline,
        "classes": list(pipeline.named_steps["classifier"].classes_),
        "feature_columns": config.feature_columns,
        "id_column": config.id_column,
        "target": config.target,
        "config_snapshot": {
            "model": {"type": config.model.type, "params": config.model.params},
            "cv": {
                "n_splits": config.cv.n_splits,
                "scoring": config.cv.scoring,
                "random_state": config.cv.random_state,
            },
        },
        "cv_metrics": {"scoring": config.cv.scoring, "mean": cv_mean, "std": cv_std},
        "versions": _library_versions(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out)
    print(f"Artefacto guardado en: {out}")

    return artifact["cv_metrics"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el clasificador de priceRange.")
    parser.add_argument("--data", help="Ruta al CSV crudo de entrenamiento.")
    parser.add_argument("--out", help="Ruta de salida del artefacto .joblib.")
    parser.add_argument("--config", default="config.yaml", help="Ruta a config.yaml.")
    args = parser.parse_args()

    config = load_config(args.config)
    data_path = args.data or config.paths.raw_data
    out_path = args.out or config.paths.model_artifact

    train(config, data_path, out_path)


if __name__ == "__main__":
    main()
