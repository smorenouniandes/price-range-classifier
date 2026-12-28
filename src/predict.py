"""CLI de inferencia: CSV crudo (sin priceRange) -> CSV con uid + clase predicha.

Contrato (del enunciado):
- Entrada: CSV con el mismo esquema que challenge_train.csv, sin la columna priceRange.
- Salida: CSV con el uid y la clase predicha de cada registro.
- El número de filas de salida es igual al de entrada.

Uso:
    uv run python -m src.predict --input data/nuevos.csv --output predicciones.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import load_config
from .data import load_raw, sanitize_numeric_thousands, validate_schema


def load_artifact(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en: {path}. "
            "Entrena primero con `python -m src.train`."
        )
    return joblib.load(path)


def predict(
    input_path: str,
    output_path: str,
    model_path: str,
    config_path: str = "config.yaml",
) -> pd.DataFrame:
    """Genera predicciones y escribe el CSV de salida. Devuelve el DataFrame de salida."""
    config = load_config(config_path)
    artifact = load_artifact(model_path)

    df = load_raw(input_path)
    if config.sanitize_corrupted_decimals:
        df = sanitize_numeric_thousands(df, config.numeric, config)

    # El esquema de inferencia es id + features, SIN la columna target.
    validate_schema(df, config.required_input_columns)

    pipeline = artifact["pipeline"]
    feature_cols = artifact["feature_columns"]
    id_col = artifact["id_column"]

    X = df[feature_cols]
    preds = pipeline.predict(X)

    out = pd.DataFrame({id_col: df[id_col].values, config.target: preds})
    assert len(out) == len(df), "La salida debe tener tantas filas como la entrada."

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Predicciones escritas en: {out_path} ({len(out)} filas)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Inferencia del clasificador de priceRange.")
    parser.add_argument("--input", required=True, help="Ruta del CSV de entrada (sin priceRange).")
    parser.add_argument("--output", required=True, help="Ruta del CSV de salida (uid + clase).")
    parser.add_argument("--config", default="config.yaml", help="Ruta a config.yaml.")
    parser.add_argument("--model", default=None, help="Ruta al artefacto del modelo.")
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = args.model or config.paths.model_artifact
    predict(args.input, args.output, model_path, args.config)


if __name__ == "__main__":
    main()
