"""Grid search for the linear models' hyperparameters (Part B)."""
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.shared.core_utils import (
    N_FOLDS,
    RESULTS_ROOT,
    compute_metrics,
    n_numeric_columns,
)
from src.shared.experiment import choose_models, fit_predict
from src.shared.stages import choose_stage, load_data
from src.shared.tuning import tune_family, validation_scores
from src.tuned_models.run_linear import build_model

warnings.filterwarnings("ignore", category=ConvergenceWarning)  # Huber at a low max_iter is part of the search

# Every linear model gets the same feature options, so they compare fairly:
#   clip:       clip the scaled numeric columns to [-clip, +clip] (None = no clipping)
#   year_cross: add every one-hot column x scaled Year (brand/model-specific depreciation)
FEATURE_OPTIONS = {"clip": [None, 3, 5], "year_cross": [False, True]}

# model name: (CSV name, parameter grid)
PARAM_GRIDS = {
    # 13 x 2 x 6 = 156 combinations. solver / tol are not tuned: every solver reaches the same solution
    # (best val RMSE per solver differed by < 0.2% in the earlier full search)
    "Ridge": ("linear_tuning_ridge", {
        "alpha": [float(a) for a in np.logspace(-3, 3, 13)],  # 0.001 ... 1000, half a decade apart
        "fit_intercept": [True, False],
        **FEATURE_OPTIONS,
    }),
    # 5 x 3 x 2 x 6 = 180 combinations (slow: ~18 s per fit at max_iter 100, ~98 s at 500)
    "Huber": ("linear_tuning_huber", {
        "epsilon": [1.35, 1.75, 2.0, 2.5, 3.0],  # 1.35 = sklearn default
        "alpha": [1e-5, 1e-3, 1e-1],
        "max_iter": [100, 500],
        **FEATURE_OPTIONS,
    }),
    # 5 x 2 x 2 x 6 = 120 combinations
    "Polynomial Regression": ("linear_tuning_polynomial", {
        "degree": [2, 3, 4, 5, 6],
        "interaction_only": [True, False],  # True = only cross terms (x1*x2), no squares (x1^2)
        "fit_intercept": [True, False],
        **FEATURE_OPTIONS,
    }),
}

# A polynomial can look best on the single validation split by luck and still explode on other rows, so the TOP_N
# settings by val_RMSE are re-scored with 5-fold CV (same folds as run_linear.py) and the best is chosen on mean CV RMSE.
TOP_N = 8


def polynomial_params(row):
    """One row of the tuning CSV -> parameters for build_model (clip is saved as "None" or a number)."""
    clip = None if pd.isna(row["clip"]) or row["clip"] == "None" else float(row["clip"])
    return {"degree": int(row["degree"]), "interaction_only": bool(row["interaction_only"]),
            "fit_intercept": bool(row["fit_intercept"]), "clip": clip, "year_cross": bool(row["year_cross"])}


def cv_check_polynomial(stage, n_numeric):
    """5-fold CV of the TOP_N polynomial settings. Saves results/<stage>/linear_tuning_polynomial_cv.csv (best = last row)."""
    tuning = pd.read_csv(RESULTS_ROOT / stage / f"{PARAM_GRIDS['Polynomial Regression'][0]}.csv")
    top = tuning[np.isfinite(tuning["val_RMSE"])].nsmallest(TOP_N, "val_RMSE")
    folds = [load_data(stage, fold) for fold in range(N_FOLDS)]

    rows = []
    for val_rank, (_, row) in enumerate(top.iterrows(), start=1):
        params = polynomial_params(row)
        fold_metrics = []
        for split in folds:
            y_pred = fit_predict(partial(build_model, "Polynomial Regression", params, n_numeric), split)["y_pred"]
            try:
                fold_metrics.append(compute_metrics(split.y_test, y_pred, split.inverse_transform_price))
            except ValueError:  # predictions too large even for float64
                fold_metrics.append({"RMSE": np.inf, "MAE": np.inf, "R2": -np.inf, "MAPE": np.inf})
        table = pd.DataFrame(fold_metrics)
        rows.append({**params, "val_rank": val_rank, "val_RMSE": row["val_RMSE"],
                     **{f"cv_{m}_mean": table[m].mean() for m in table}, **{f"cv_{m}_std": table[m].std() for m in table},
                     **{f"fold{i + 1}_R2": r2 for i, r2 in enumerate(table["R2"])}})
        print(f"  {params}: val RMSE {row['val_RMSE']:,.0f} | CV RMSE {table['RMSE'].mean():,.0f} | CV R2 {table['R2'].mean():.4f}")

    result = pd.DataFrame(rows).sort_values("cv_RMSE_mean", ascending=False).round(4)
    result["clip"] = result["clip"].astype(object).where(result["clip"].notna(), "None")
    path = RESULTS_ROOT / stage / "linear_tuning_polynomial_cv.csv"
    result.to_csv(path, index=False)

    best = polynomial_params(result.iloc[-1])
    print(f"\nBest Polynomial Regression parameters by 5-fold CV: {best} | saved {path} (best = last row)")
    print(f'Put this in BEST_PARAMS in src/tuned_models/run_linear.py:\n        "Polynomial Regression": {best},')


def main():
    stage = choose_stage("B")
    names = choose_models(list(PARAM_GRIDS), "tune")
    split = load_data(stage)
    n_numeric = n_numeric_columns(split)

    def make_evaluate(name):
        def evaluate(params):
            model = build_model(name, params, n_numeric)
            model.fit(split.X_train, split.y_train.ravel())
            try:
                return validation_scores(split, model.predict(split.X_val))
            except ValueError:  # predictions too large even for float64
                return {"val_RMSE": np.inf, "val_MAE": np.inf, "val_R2": -np.inf, "val_MAPE": np.inf}
        return evaluate

    tune_family(stage, names, PARAM_GRIDS, make_evaluate, "src/tuned_models/run_linear.py")
    if "Polynomial Regression" in names:
        print(f"\n===== Polynomial Regression: 5-fold CV re-check of the top {TOP_N} settings by val_RMSE =====")
        cv_check_polynomial(stage, n_numeric)


if __name__ == "__main__":
    main()
