import numpy as np
import pandas as pd

from src.config import load_config
from src.features import build_preprocessor


def _sample_df():
    return pd.DataFrame(
        {
            "uid": [1, 2, 3, 4],
            "latitude": [30.3, 30.4, np.nan, 30.6],
            "longitude": [-97.8, -97.7, -97.9, -97.6],
            "garageSpaces": [0, 1, 2, 1],
            "yearBuilt": [1990, 2000, 2010, 1985],
            "numOfPatioAndPorchFeatures": [0, 1, 2, 0],
            "lotSizeSqFt": [5000, 6000, 7000, np.nan],
            "avgSchoolRating": [6.0, 7.0, 5.0, 8.0],
            "MedianStudentsPerTeacher": [15, 16, 14, 17],
            "numOfBathrooms": [2, 3, 1, 2],
            "numOfBedrooms": [3, 4, 2, 3],
            "homeType": ["Single Family", "Condo", "Single Family", "Townhouse"],
            "city": ["austin", "austin", "pflugerville", "austin"],
            "hasSpa": [True, False, True, False],
        }
    )


def test_preprocessor_no_nulls_in_output():
    cfg = load_config("config.yaml")
    pre = build_preprocessor(cfg)
    X = _sample_df()
    out = pre.fit_transform(X)
    assert not np.isnan(np.asarray(out, dtype=float)).any()


def test_unseen_city_does_not_break():
    cfg = load_config("config.yaml")
    pre = build_preprocessor(cfg)
    train = _sample_df()
    pre.fit(train)
    # Ciudad nunca vista en entrenamiento.
    test = _sample_df()
    test.loc[0, "city"] = "ciudad_inventada_xyz"
    out = pre.transform(test)  # no debe lanzar
    assert out.shape[0] == len(test)


def test_unseen_hometype_does_not_break():
    cfg = load_config("config.yaml")
    pre = build_preprocessor(cfg)
    train = _sample_df()
    pre.fit(train)
    test = _sample_df()
    test.loc[0, "homeType"] = "TipoDesconocido"
    out = pre.transform(test)
    assert out.shape[0] == len(test)


def test_city_collapsed_to_two_categories():
    cfg = load_config("config.yaml")
    pre = build_preprocessor(cfg)
    X = _sample_df()
    pre.fit(X)
    # austin + other => el OHE de city produce 2 columnas como mucho.
    city_ohe = pre.named_transformers_["city"].named_steps["ohe"]
    assert len(city_ohe.categories_[0]) == 2
