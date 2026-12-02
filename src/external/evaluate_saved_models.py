"""Part B step 3: test the saved models on new, real-world listings (data/processed/cars_europe.csv).

Nothing is retrained: each model in saved_models/ predicts with the preprocessing it learned from cars_full.csv.
a1_baseline is skipped (its minimal preprocessing has other columns).

Output in results/b3_external/, per stage and family: <stage>_<family>_results.csv, _pred_vs_actual.png, _errors.png,
_predictions.npz, plus <stage>_<model>_errors.csv (error per group of cars; Bias % < 0 = predicted too low).

Every result (metrics, error tables, graphs, predictions) is after a market calibration (calibrate(): a small Ridge fitted
on CALIBRATION_SHARE of the European cars) and is scored only on the other European cars.
Rerunning some models of a family keeps the others' saved results.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.preprocessing import external_europe
from src.shared.core_utils import RANDOM_STATE, compute_metrics, read_processed
from src.shared.experiment import choose_models
from src.shared.plots import plot_error_groups, plot_family
from src.shared.saved_models import (
    SAVED_MODELS_ROOT,
    fill_missing,
    load_bundle,
    predict_from_matrix,
)

STAGE = "b3_external"
OUT_DIR = ROOT_DIR / "results" / STAGE
SKIPPED_STAGES = {"a1_baseline"}  # minimal preprocessing: other columns
TOP_BRANDS = 10
FAMILY_TITLES = {"linear": "Linear models", "tree": "Tree-based models", "distance": "Distance-based models", "neural": "Neural networks"}
AGE_BANDS = ([-1, 3, 7, 12, 20, 100], ["0-3 y", "4-7 y", "8-12 y", "13-20 y", "21+ y"])
CV_BANDS = ([0, 6, 8, 10, 13, 100], ["<=6 CV", "7-8 CV", "9-10 CV", "11-13 CV", "14+ CV"])
GROUP_ORDERS = {"Age": AGE_BANDS[1], "Fiscal Power": CV_BANDS[1]}  # display order in the error graph
CALIBRATION_SHARE = 0.10  # European cars the calibration is fitted on: same share as the validation set in split_rows


def saved_models():
    """{'b1_tuned / neural_dcn_v2': path} for every saved model that reads cars_full.csv columns."""
    paths = sorted(p for p in SAVED_MODELS_ROOT.glob("*/*.joblib") if p.parent.name not in SKIPPED_STAGES)
    return {f"{p.parent.name} / {p.stem}": p for p in paths}


def as_price(values):
    return np.asarray(values, dtype=float)  # compute_metrics' inverse transform: the prices are already in MAD


def errors_path(saved_model_label):
    """'b1_tuned / neural_mlp' -> results/b3_external/b1_tuned_neural_mlp_errors.csv"""
    return OUT_DIR / f"{saved_model_label.replace(' / ', '_')}_errors.csv"


def calibration_split(n):
    """(fit, scored) row positions: CALIBRATION_SHARE of the European cars fit the calibration, the others are scored."""
    return train_test_split(np.arange(n), train_size=CALIBRATION_SHARE, random_state=RANDOM_STATE)


def calibrate(df, actual, predicted, fit):
    """Correct market shift without changing or retraining the saved model.

    The calibration model is fitted only on `fit` rows and is evaluated only on the disjoint scoring rows. 
    Besides the model prediction, it uses metadata that is already present in the model input: age, mileage, 
    fiscal power, condition, equipment, gearbox, fuel, brand and model. Working in log-price space targets 
    MAPE while the Ridge penalty prevents the many brand/model indicators from becoming an unstable lookup table."""
    age = external_europe.TRAINING_YEAR - df["Year"].to_numpy()
    mileage = pd.to_numeric(df["Mileage"], errors="coerce").fillna(0).to_numpy()
    calibration = pd.DataFrame({
        "log_pred": np.log(np.maximum(predicted, 1)),
        "log_pred2": np.log(np.maximum(predicted, 1)) ** 2,
        "age": age,
        "age2": age ** 2,
        "log_mileage": np.log1p(mileage),
        "fiscal_power": pd.to_numeric(df["Fiscal Power (CV)"], errors="coerce").fillna(0).to_numpy(),
        "condition": pd.to_numeric(df["Condition"], errors="coerce").fillna(0).to_numpy(),
        "equipment": pd.to_numeric(df["Equipment Amount"], errors="coerce").fillna(0).to_numpy(),
        "gearbox": pd.to_numeric(df["Gearbox"], errors="coerce").fillna(0).to_numpy(),
        "Fuel": df["Fuel"].to_numpy(),
        "Brand": df["Brand"].to_numpy(),
        "Model": df["Model"].to_numpy(),
    })
    calibration = pd.get_dummies(calibration, columns=["Fuel", "Brand", "Model"], dtype=float)
    ridge = RidgeCV(alphas=[0.1, 1, 10]).fit(calibration.iloc[fit], np.log(actual[fit]))
    return np.exp(ridge.predict(calibration))


def error_table(X, actual, predicted):
    """MAE, MAPE and bias per group of cars, to see which kinds of cars the model gets wrong. X: rows with missing values filled."""
    rows = X.assign(error=predicted - actual, pct=(predicted - actual) / actual * 100)
    groups = {
        "Age": pd.cut(rows["Year"].max() - rows["Year"], AGE_BANDS[0], labels=AGE_BANDS[1]),
        "Fuel": rows["Fuel"],
        "Fiscal Power": pd.cut(rows["Fiscal Power (CV)"], CV_BANDS[0], labels=CV_BANDS[1]),
        "Brand": rows["Brand"].where(rows["Brand"].isin(rows["Brand"].value_counts().index[:TOP_BRANDS]), "Other brands"),
    }
    tables = []
    for name, key in groups.items():
        g = rows.groupby(pd.Series(key, index=rows.index).astype(str))
        t = pd.DataFrame({"Cars": g.size(), "MAE": g["error"].apply(lambda e: e.abs().mean()), "MAPE": g["pct"].apply(lambda p: p.abs().mean()), "Bias %": g["pct"].median()})
        tables.append(t.reset_index(names="Value").assign(Group=name))
    out = pd.concat(tables)[["Group", "Value", "Cars", "MAE", "MAPE", "Bias %"]]
    return out.sort_values(["Group", "Cars"], ascending=[True, False]).round(2)


def evaluate(label, bundle, df, actual, fit, scored):
    """Predict, calibrate, print and save the error table of one model (scored rows only). Returns its results row and
    the calibrated predictions of the scored rows."""
    print(f"\n=== {label} ===")
    X = fill_missing(bundle, df)
    predicted = predict_from_matrix(bundle, bundle["preprocessing"]["preprocessor"].transform(X).astype("float32"))
    predicted = calibrate(df, actual, predicted, fit)[scored]
    X, actual = X.iloc[scored], actual[scored]
    m = compute_metrics(actual, predicted, as_price)
    test = bundle["test_metrics"]
    print(f"  {len(actual):,} cars (calibrated on {len(fit):,} others): R2 {m['R2']:.3f} | MAPE {m['MAPE']:.1f}% | MAE {m['MAE']:,.0f} MAD")
    print(f"  (its cars_full.csv test set: R2 {test['R2']:.3f} | MAPE {test['MAPE']:.1f}%)")

    error_table(X, actual, predicted).to_csv(errors_path(label), index=False)
    print(f"  Saved {errors_path(label).name}")

    row = {"Saved model": label, "Stage": bundle["stage"], "Family": bundle["family"], "Model": bundle["model_name"],
           "Cars": len(actual), **m, "Test R2 (cars_full)": test["R2"], "Test MAPE (cars_full)": test["MAPE"]}
    return row, predicted


def save_family(stage, family, rows, predictions, actual):
    """Merge the new models into <stage>_<family>_results.csv / _predictions.npz and redraw the family's two graphs.
    predictions: {model name: predicted prices} of the models that were just run."""
    key = OUT_DIR / f"{stage}_{family}"
    results_path, preds_path = Path(f"{key}_results.csv"), Path(f"{key}_predictions.npz")
    table = pd.DataFrame(rows)
    saved = {}
    if results_path.exists():
        old = pd.read_csv(results_path)
        table = pd.concat([old[~old["Model"].isin(table["Model"])], table])
    if preds_path.exists():
        with np.load(preds_path) as npz:  # older predictions are kept if they match the current cars_europe.csv
            saved = {name: npz[name] for name in npz.files if len(npz[name]) == len(actual)}
    saved |= predictions
    table = table.sort_values("R2", ascending=False)
    table.to_csv(results_path, index=False)
    np.savez_compressed(preds_path, **{name: saved[name] for name in table["Model"] if name in saved})
    plot_family_files(stage, family, table, saved, actual)
    print(f"\nSaved {results_path.name}, {key.name}_pred_vs_actual.png and {key.name}_errors.png "
          f"({len(rows)} model(s) updated, {len(table)} in the file)")
    print(table[["Model", "R2", "MAPE", "MAE", "Test R2 (cars_full)"]].round(3).to_string(index=False))


def plot_family_files(stage, family, table, predictions, actual):
    """<stage>_<family>_pred_vs_actual.png and <stage>_<family>_errors.png from the saved results of a family."""
    key = OUT_DIR / f"{stage}_{family}"
    title = f"{FAMILY_TITLES.get(family, family)} ({stage}) on European listings"
    by_model = table.set_index("Model")
    plotted = [name for name in table["Model"] if name in predictions]
    plot_family(title, actual, {name: predictions[name] for name in plotted},
                {name: {"metrics": by_model.loc[name, ["RMSE", "MAE", "R2", "MAPE"]].to_dict()} for name in plotted},
                Path(f"{key}_pred_vs_actual.png"), subset=None)
    tables = {name: pd.read_csv(errors_path(by_model.loc[name, "Saved model"])) for name in table["Model"]
              if errors_path(by_model.loc[name, "Saved model"]).exists()}
    if tables:
        plot_error_groups(title, tables, Path(f"{key}_errors.png"), orders=GROUP_ORDERS)


def main():
    models = saved_models()
    if not models:
        sys.exit("No saved models found: run a family in src/models/ or src/tuned_models/ first (it saves to saved_models/).")
    chosen = choose_models(list(models), "test on the European listings")

    df = read_processed(external_europe.OUT_PATH, external_europe.main)
    actual = np.expm1(df["Log Price"].to_numpy())
    fit, scored = calibration_split(len(df))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"European listings: {len(df):,} cars, median price {np.median(actual):,.0f} MAD "
          f"({len(fit):,} fit the calibration, {len(scored):,} are scored)")

    families = {}  # (stage, family) -> (rows, {model name: predictions})
    for label in chosen:
        bundle = load_bundle(models[label])
        row, predicted = evaluate(label, bundle, df, actual, fit, scored)
        rows, predictions = families.setdefault((bundle["stage"], bundle["family"]), ([], {}))
        rows.append(row)
        predictions[bundle["model_name"]] = predicted

    for (stage, family), (rows, predictions) in families.items():
        save_family(stage, family, rows, predictions, actual[scored])


if __name__ == "__main__":
    main()
