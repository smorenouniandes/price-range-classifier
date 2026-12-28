"""Tests de inferencia. Requieren un artefacto entrenado en models/model.joblib.

Se entrena un modelo pequeño una sola vez por sesión (fixture de módulo) sobre
una muestra del dataset real, para no depender de un artefacto previo ni tardar.
"""

import pandas as pd
import pytest

from src.config import load_config
from src.data import load_raw
from src.predict import predict
from src.train import train


CLASSES = {"0-250000", "250000-350000", "350000-450000", "450000-650000", "650000+"}


@pytest.fixture(scope="module")
def trained_model(tmp_path_factory):
    cfg = load_config("config.yaml")
    df = load_raw(cfg.paths.raw_data).sample(400, random_state=0)
    tmp = tmp_path_factory.mktemp("artifacts")
    sample_csv = tmp / "train_sample.csv"
    df.to_csv(sample_csv, index=False)
    model_path = tmp / "model.joblib"
    # num_leaves bajo para que el fit de prueba sea rápido.
    cfg.model.params["n_estimators"] = 50
    train(cfg, str(sample_csv), str(model_path))
    return cfg, str(model_path)


def _input_without_target(cfg):
    df = load_raw(cfg.paths.raw_data).sample(30, random_state=1)
    return df.drop(columns=[cfg.target])


def test_output_has_uid_and_class(trained_model, tmp_path):
    cfg, model_path = trained_model
    in_df = _input_without_target(cfg)
    in_csv = tmp_path / "input.csv"
    in_df.to_csv(in_csv, index=False)
    out_csv = tmp_path / "out.csv"

    predict(str(in_csv), str(out_csv), model_path, "config.yaml")

    out = pd.read_csv(out_csv)
    assert list(out.columns) == [cfg.id_column, cfg.target]
    # Filas de salida == filas de entrada.
    assert len(out) == len(in_df)
    # Todas las clases predichas son válidas.
    assert set(out[cfg.target].unique()).issubset(CLASSES)
    # Los uid de salida son los mismos de entrada.
    assert set(out[cfg.id_column]) == set(in_df[cfg.id_column])


def test_missing_column_fails_clearly(trained_model, tmp_path):
    cfg, model_path = trained_model
    in_df = _input_without_target(cfg).drop(columns=["latitude"])
    in_csv = tmp_path / "bad.csv"
    in_df.to_csv(in_csv, index=False)
    out_csv = tmp_path / "out.csv"

    with pytest.raises(ValueError) as exc:
        predict(str(in_csv), str(out_csv), model_path, "config.yaml")
    assert "latitude" in str(exc.value)
