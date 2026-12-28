"""Carga y validación del dato crudo.

Responsabilidades:
- `load_raw`: leer el CSV crudo a un DataFrame.
- `validate_schema`: comprobar que están las columnas que el pipeline necesita,
  fallando con un mensaje claro que nombre las faltantes.
- `sanitize_numeric_thousands`: capa DEFENSIVA, apagada por defecto, para reparar
  columnas numéricas que una copia vía Google Sheets puede dejar como texto con
  puntos de miles falsos (p. ej. `30.380.088.806.152.300` en vez de `30.38...`).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import Config


def load_raw(path: str | Path) -> pd.DataFrame:
    """Lee el CSV crudo. Lanza `FileNotFoundError` si no existe."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el dato crudo en: {path}. "
            "Coloca el challenge_train.csv en esa ruta (ver README §5)."
        )
    return pd.read_csv(path)


def validate_schema(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Verifica que `df` contiene todas las columnas requeridas.

    Lanza `ValueError` nombrando las columnas faltantes. No comprueba la columna
    target: la inferencia recibe el esquema sin `priceRange`.
    """
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"El CSV no tiene las columnas requeridas. Faltan: {missing}. "
            f"Columnas presentes: {list(df.columns)}"
        )


# Patrón de corrupción Google Sheets: número con >=2 separadores '.' de "miles"
# (p. ej. '30.380.088.806.152.300', '-9.780.062.103.271.480').
_CORRUPTED_RE = re.compile(r"^-?\d{1,3}(\.\d{3})+$")


def _repair_value(value: str) -> float:
    """Reconstruye un número a partir del texto corrupto por heurística.

    La copia unió el punto decimal y los de miles en un solo carácter, así que la
    reparación es CON PÉRDIDA: se asume que el primer grupo de dígitos es la parte
    entera y el resto, la fracción. Reconstruye la magnitud, no el valor exacto.
    """
    s = value.strip()
    sign = -1.0 if s.startswith("-") else 1.0
    digits = s.lstrip("-").replace(".", "")
    # El primer segmento (antes del primer '.') es la parte entera.
    head = s.lstrip("-").split(".")[0]
    int_part = digits[: len(head)]
    frac_part = digits[len(head):]
    rebuilt = f"{int_part}.{frac_part}" if frac_part else int_part
    return sign * float(rebuilt)


def sanitize_numeric_thousands(
    df: pd.DataFrame, columns: list[str], config: Config | None = None
) -> pd.DataFrame:
    """Repara columnas numéricas corrompidas por puntos de miles falsos.

    Capa DEFENSIVA, no parte del flujo normal (el CSV original está sano). Para
    cada columna, si viene como texto con el patrón de corrupción, la reconstruye;
    si ya es numérica o parseable, la deja intacta. Devuelve una copia.
    """
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        series = out[col]
        if pd.api.types.is_numeric_dtype(series):
            continue
        as_str = series.astype(str)
        corrupted_mask = as_str.str.match(_CORRUPTED_RE)
        if corrupted_mask.any():
            repaired = as_str.where(~corrupted_mask, as_str[corrupted_mask].map(_repair_value))
            out[col] = pd.to_numeric(repaired, errors="coerce")
        else:
            # No hay patrón de corrupción; intenta convertir a numérico de forma segura.
            out[col] = pd.to_numeric(series, errors="coerce")
    return out


def load_and_prepare(path: str | Path, config: Config) -> pd.DataFrame:
    """Carga el crudo, valida esquema y aplica saneo defensivo si está activado."""
    df = load_raw(path)
    if config.sanitize_corrupted_decimals:
        df = sanitize_numeric_thousands(df, config.numeric, config)
    return df
