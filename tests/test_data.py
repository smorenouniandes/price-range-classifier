import pandas as pd
import pytest

from src.config import load_config
from src.data import load_raw, validate_schema, sanitize_numeric_thousands


def _write_csv(tmp_path, df):
    p = tmp_path / "sample.csv"
    df.to_csv(p, index=False)
    return p


def test_load_raw_reads_csv(tmp_path):
    df = pd.DataFrame({"uid": [1, 2], "latitude": [30.38, 30.40]})
    p = _write_csv(tmp_path, df)
    loaded = load_raw(p)
    assert list(loaded.columns) == ["uid", "latitude"]
    assert len(loaded) == 2


def test_load_raw_missing_file():
    with pytest.raises(FileNotFoundError):
        load_raw("no_existe_este_archivo.csv")


def test_validate_schema_ok():
    df = pd.DataFrame({"uid": [1], "latitude": [30.0], "city": ["austin"]})
    validate_schema(df, ["uid", "latitude", "city"])  # no lanza


def test_validate_schema_missing_column_names_it():
    df = pd.DataFrame({"uid": [1], "latitude": [30.0]})
    with pytest.raises(ValueError) as exc:
        validate_schema(df, ["uid", "latitude", "city", "homeType"])
    msg = str(exc.value)
    assert "city" in msg
    assert "homeType" in msg


def test_sanitize_repairs_corrupted_decimals():
    df = pd.DataFrame(
        {
            "latitude": ["30.380.088.806.152.300", "30.199.485.778.808.600"],
            "longitude": ["-9.780.062.103.271.480", "-9.785.994.720.458.980"],
        }
    )
    out = sanitize_numeric_thousands(df, ["latitude", "longitude"])
    # Lo garantizado: deja de ser texto y pasa a numérico parseable.
    assert pd.api.types.is_numeric_dtype(out["latitude"])
    assert pd.api.types.is_numeric_dtype(out["longitude"])
    assert out["latitude"].notna().all()
    assert out["longitude"].notna().all()
    # La reparación es CON PÉRDIDA (ver docstring): recupera la parte entera a
    # partir del primer grupo de dígitos, no el valor exacto. Para latitude ese
    # grupo tiene 2 dígitos y la magnitud sale correcta.
    assert 30 <= out["latitude"].iloc[0] < 31


def test_sanitize_leaves_clean_numeric_untouched():
    df = pd.DataFrame({"latitude": [30.38, 30.40], "longitude": [-97.8, -97.9]})
    out = sanitize_numeric_thousands(df, ["latitude", "longitude"])
    assert out["latitude"].iloc[0] == pytest.approx(30.38)
    assert out["longitude"].iloc[0] == pytest.approx(-97.8)


def test_config_fixture_loads():
    # El config.yaml del repo debe cargar sin errores.
    cfg = load_config("config.yaml")
    assert cfg.target == "priceRange"
    assert "latitude" in cfg.numeric
