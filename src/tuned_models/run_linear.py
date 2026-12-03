"""Tuned linear models (Part B): trains Ridge, Huber and Polynomial Regression with BEST_PARAMS and reports 5-fold CV and test results."""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.preprocessing import full
from src.shared.core_utils import RANDOM_STATE, n_numeric_columns
from src.shared.experiment import choose_models, fit_predict, run_family
from src.shared.stages import choose_stage, load_data

BEST_PARAMS = {
    "b1_tuned": {
        "Ridge": {'alpha': 0.31622776601683794, 'fit_intercept': True, 'clip': 3, 'year_cross': True},
        "Huber": {'epsilon': 2.5, 'alpha': 0.1, 'max_iter': 500, 'clip': 3, 'year_cross': True},
        "Polynomial Regression": {'degree': 2, 'interaction_only': False, 'fit_intercept': False, 'clip': 3.0, 'year_cross': True},  # chosen on 5-fold CV RMSE
    },
}


def year_position(n_numeric):
    """Index of the scaled Year column in X, counted from the end (numeric columns keep their CSV order)."""
    numeric = pd.read_csv(full.OUT_PATH, nrows=1).drop(columns="Log Price").select_dtypes(include="number").columns
    return list(numeric).index("Year") - n_numeric


def clip_values(X, limit):
    """Clip every value to [-limit, +limit]. Learns nothing from the data (module-level so the model can be saved)."""
    return np.clip(X, -limit, limit)


def one_hot_times_year(X, n_numeric, year_col):
    """Every one-hot column (all columns before the numeric ones) multiplied by the scaled Year column."""
    X = np.asarray(X)
    return X[:, :-n_numeric] * X[:, [year_col]]


def clip_step(clip):
    """Clip the scaled numeric columns to [-clip, +clip], or leave them unchanged (clip=None)."""
    return "passthrough" if clip is None else FunctionTransformer(clip_values, kw_args={"limit": float(clip)})


def feature_columns(numeric_steps, n_numeric, year_cross):
    """Numeric columns through numeric_steps, one-hots unchanged, plus every one-hot x scaled Year if year_cross.
    Slices instead of lambdas so the model can be saved; numeric columns are the last n_numeric."""
    parts = [("numeric", numeric_steps, slice(-n_numeric, None)), ("one_hot", "passthrough", slice(0, -n_numeric))]
    if year_cross:
        parts.append(("year_cross", FunctionTransformer(
            one_hot_times_year, kw_args={"n_numeric": n_numeric, "year_col": year_position(n_numeric)}), slice(0, None)))  # every column
    return ColumnTransformer(parts)


def build_model(name, params, n_numeric):
    # clip=None and year_cross=False (also the default when missing) give exactly the original model of each name
    params = dict(params)
    clip, year_cross = params.pop("clip", None), params.pop("year_cross", False)
    if name in ("Ridge", "Huber"):
        model = Ridge(**params, random_state=RANDOM_STATE) if name == "Ridge" else HuberRegressor(**params)
        if clip is None and not year_cross:
            return model
        return Pipeline([("features", feature_columns(clip_step(clip), n_numeric, year_cross)), ("model", model)])
    if name == "Polynomial Regression":
        numeric_steps = Pipeline([
            ("clip", clip_step(clip)),
            ("poly", PolynomialFeatures(degree=params["degree"], interaction_only=params["interaction_only"], include_bias=False)),
        ])
        return Pipeline([("poly", feature_columns(numeric_steps, n_numeric, year_cross)),
                         # float64 so huge predictions keep their real value: in float32 (the data's type) the price
                         # overflowed to inf above a log price of ~88 (float32 max 3.4e38, float64 max 1.8e308)
                         ("float64", FunctionTransformer(np.asarray, kw_args={"dtype": np.float64})),
                         ("linreg", LinearRegression(fit_intercept=params["fit_intercept"]))])
    raise ValueError(f"Unknown model: {name}")


def main():
    stage = choose_stage("B")
    params = BEST_PARAMS[stage]
    names = choose_models(list(params), "run")
    split = load_data(stage)
    n_numeric = n_numeric_columns(split)
    models = {name: partial(fit_predict, partial(build_model, name, params[name], n_numeric)) for name in names}
    run_family(stage, split, "linear", "Linear models", models, tuned_params=params)


if __name__ == "__main__":
    # Run main() from the module imported as src.tuned_models.run_linear, so the saved Polynomial / clipped models refer to
    # clip_values / one_hot_times_year by that name and not by "__main__" (see src/shared/saved_models.py)
    from src.tuned_models import run_linear
    run_linear.main()
