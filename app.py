"""Interactive Car Price Prediction prototype using the best B2 Ensemble model.

Run with:
    streamlit run app.py   (from the project folder, as in the README)
"""
import difflib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing.full import (
    CONDITION_ORDER,
    FEATURE_COLUMNS,
    clean_brand,
    clean_model,
)
from src.shared.saved_models import fill_missing, load_bundle, predict_from_matrix

MODEL_PATH = ROOT_DIR / "saved_models" / "b2_ensemble" / "PR_GB_KR_MLP_stacking_ridge.joblib"
DATA_PATH = ROOT_DIR / "data" / "processed" / "cars_full.csv"

st.set_page_config(
    page_title="Car Price Predictor — Ensemble",
    page_icon="🚗",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner="Loading best ensemble model (PR + GB + KR + MLP Stacking Ridge)...")
def load_ensemble_bundle():
    return load_bundle(MODEL_PATH)


@st.cache_data(show_spinner="Loading cars_full.csv reference dataset...")
def load_reference_data():
    df = pd.read_csv(
        DATA_PATH,
        usecols=["Brand", "Model", "Fuel", "Year", "Mileage", "Fiscal Power (CV)", "Equipment Amount", "Log Price"],
    )
    df["Price"] = np.expm1(df["Log Price"])
    brands_lower = {b.lower(): b for b in df["Brand"].unique()}
    brand_counts = df["Brand"].value_counts().to_dict()
    brand_models = (
        df.groupby("Brand")["Model"]
        .apply(lambda s: sorted(s.unique().tolist()))
        .to_dict()
    )
    pair_counts = df.groupby(["Brand", "Model"]).size().to_dict()
    all_models = sorted(df["Model"].unique().tolist())
    return {
        "df": df,
        "brands_lower": brands_lower,
        "brand_counts": brand_counts,
        "brand_models": brand_models,
        "pair_counts": pair_counts,
        "all_models": all_models,
    }


def resolve_brand(user_input: str, ref: dict) -> tuple[str | None, list[str]]:
    raw = user_input.strip()
    if not raw:
        return None, []
    cleaned = clean_brand(raw)
    for candidate in (raw, cleaned):
        matched = ref["brands_lower"].get(candidate.lower())
        if matched is not None:
            return matched, []
    suggestions = difflib.get_close_matches(
        cleaned, list(ref["brand_counts"].keys()), n=5, cutoff=0.45
    )
    return None, suggestions


def resolve_model(brand_matched: str | None, user_input: str, ref: dict) -> tuple[str | None, bool, list[str]]:
    """Return (matched_model, exists_for_brand, close_suggestions)."""
    raw = user_input.strip()
    if not raw:
        return None, False, []
    cleaned = clean_model(brand_matched or "", raw)
    if brand_matched is not None:
        brand_models = ref["brand_models"].get(brand_matched, [])
        brand_models_lower = {m.lower(): m for m in brand_models}
        for candidate in (cleaned, raw.lower()):
            if candidate in brand_models_lower:
                return brand_models_lower[candidate], True, []
        suggestions = difflib.get_close_matches(cleaned, brand_models, n=5, cutoff=0.45)
        in_other_brand = cleaned in ref["all_models"]
        return (cleaned if in_other_brand else None), False, suggestions

    all_models_lower = {m.lower(): m for m in ref["all_models"]}
    for candidate in (cleaned, raw.lower()):
        if candidate in all_models_lower:
            return all_models_lower[candidate], False, []
    suggestions = difflib.get_close_matches(cleaned, ref["all_models"], n=5, cutoff=0.5)
    return None, False, suggestions


def main():
    st.title("Used Car Price Prediction Prototype")
    st.caption(
        "Powered by the best B2 Ensemble: Stacking (Ridge) over Polynomial Regression, "
        "Gradient Boosting, Kernel Regression, and MLP."
    )

    bundle = load_ensemble_bundle()
    ref = load_reference_data()
    metrics = bundle["test_metrics"]

    with st.sidebar:
        st.header("Model Performance (Test Set)")
        st.metric("R2 Score", f"{metrics['R2']:.4f}")
        st.metric("MAE", f"{metrics['MAE']:,.0f} MAD")
        st.metric("RMSE", f"{metrics['RMSE']:,.0f} MAD")
        st.metric("MAPE", f"{metrics['MAPE']:.2f}%")
        st.divider()
        st.caption(f"Reference dataset: `cars_full.csv` ({len(ref['df']):,} cars, {len(ref['brand_counts'])} brands, {len(ref['all_models'])} models)")

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.subheader("1. Brand & Model (Verified against cars_full.csv)")
        b_col, m_col = st.columns(2)
        with b_col:
            brand_input = st.text_input("Brand", value="Dacia", placeholder="e.g. Dacia, Renault, BMW")
        with m_col:
            model_input = st.text_input("Model", value="logan", placeholder="e.g. logan, clio, serie 3")

        matched_brand, brand_suggestions = resolve_brand(brand_input, ref)
        matched_model, pair_valid, model_suggestions = resolve_model(matched_brand, model_input, ref)

        if not brand_input.strip():
            st.warning("Please enter a car brand.")
        elif matched_brand is not None:
            st.success(
                f"Brand **{matched_brand}** found in `cars_full.csv` "
                f"({ref['brand_counts'][matched_brand]:,} listings)."
            )
        else:
            msg = f"Brand **'{brand_input.strip()}'** was NOT found in `cars_full.csv`."
            if brand_suggestions:
                msg += f" Did you mean: {', '.join(brand_suggestions)}?"
            st.error(msg)

        if not model_input.strip():
            st.warning("Please enter a car model.")
        elif matched_brand is not None and pair_valid:
            pair_n = ref["pair_counts"].get((matched_brand, matched_model), 0)
            st.success(
                f"Model **{matched_model}** for **{matched_brand}** found in `cars_full.csv` "
                f"({pair_n:,} listings)."
            )
        elif matched_brand is not None and not pair_valid:
            if matched_model is not None:
                msg = (
                    f"Model **'{matched_model}'** exists in `cars_full.csv`, "
                    f"but NOT under brand **{matched_brand}**."
                )
            else:
                msg = f"Model **'{model_input.strip()}'** was NOT found for **{matched_brand}** in `cars_full.csv`."
            if model_suggestions:
                msg += f" Closest {matched_brand} models: {', '.join(model_suggestions)}."
            st.error(msg)
        else:
            if matched_model is not None:
                st.info(f"Model **{matched_model}** exists in `cars_full.csv`, waiting for a valid brand.")
            else:
                msg = f"Model **'{model_input.strip()}'** was NOT found in `cars_full.csv`."
                if model_suggestions:
                    msg += f" Similar models: {', '.join(model_suggestions)}."
                st.error(msg)

        if matched_brand is not None:
            with st.expander(f"View all {len(ref['brand_models'][matched_brand])} models for {matched_brand} in cars_full.csv"):
                st.write(", ".join(ref["brand_models"][matched_brand]))

        st.subheader("2. Categorical Specifications")
        c1, c2 = st.columns(2)
        with c1:
            fuel = st.selectbox("Fuel Type", options=["Diesel", "Petrol", "Hybrid", "Electric", "LPG"], index=0)
            gearbox_label = st.selectbox("Gearbox", options=["Manual", "Automatic"], index=0)
        with c2:
            condition_options = ["New", "Excellent", "Very Good", "Good", "Fair", "Damaged", "For Parts"]
            condition_label = st.selectbox("Condition", options=condition_options, index=2)
            doors = st.selectbox("Number of Doors", options=[5, 3], index=0)

        st.subheader("3. Numerical Specifications")
        year = st.slider("Year", min_value=1980, max_value=2024, value=2018, step=1)

        mileage_above = st.checkbox("Mileage above 500,000 km", value=False)
        mileage = st.slider(
            "Mileage (km)",
            min_value=2500,
            max_value=500000,
            value=120000,
            step=2500,
            disabled=mileage_above,
        )
        effective_mileage = 500000 if mileage_above else mileage

        fp_above = st.checkbox("Fiscal Power above 41 CV", value=False)
        fiscal_power = st.slider(
            "Fiscal Power (CV)",
            min_value=4,
            max_value=41,
            value=6,
            step=1,
            disabled=fp_above,
        )
        effective_fp = 41.0 if fp_above else float(fiscal_power)

        equipment_amount = st.slider("Equipment Amount (number of options)", min_value=1, max_value=15, value=5, step=1)

    with col_right:
        st.subheader("4. Price Prediction & Error Range")
        can_predict = matched_brand is not None and pair_valid

        if not can_predict:
            st.info("Enter a valid Brand and Model present in `cars_full.csv` to enable prediction.")

        predict_clicked = st.button("Predict Car Price", type="primary", disabled=not can_predict, use_container_width=True)

        if predict_clicked and can_predict:
            row = pd.DataFrame(
                [
                    {
                        "Brand": matched_brand,
                        "Model": matched_model,
                        "Fuel": fuel,
                        "Year": int(year),
                        "Condition": float(CONDITION_ORDER[condition_label]),
                        "Gearbox": 1 if gearbox_label == "Automatic" else 0,
                        "Number of Doors": float(doors),
                        "Equipment Amount": int(equipment_amount),
                        "Mileage": int(effective_mileage),
                        "Mileage Above 500000": int(mileage_above),
                        "Fiscal Power (CV)": effective_fp,
                        "Fiscal Power Above 41": int(fp_above),
                    }
                ]
            )[FEATURE_COLUMNS]

            with st.spinner("Running ensemble prediction..."):
                X_filled = fill_missing(bundle, row)
                X_proc = bundle["preprocessing"]["preprocessor"].transform(X_filled).astype("float32")
                pred_mad = float(predict_from_matrix(bundle, X_proc)[0])

            mape_frac = metrics["MAPE"] / 100.0
            mape_err = pred_mad * mape_frac
            low_mape = max(0.0, pred_mad - mape_err)
            high_mape = pred_mad + mape_err

            mae = metrics["MAE"]
            low_mae = max(0.0, pred_mad - mae)
            high_mae = pred_mad + mae

            rmse = metrics["RMSE"]
            low_rmse = max(0.0, pred_mad - rmse)
            high_rmse = pred_mad + rmse

            st.metric("Predicted Price", f"{pred_mad:,.0f} MAD")

            r1, r2 = st.columns(2)
            with r1:
                st.metric(
                    f"Relative Error Range (±{metrics['MAPE']:.1f}% MAPE)",
                    f"{low_mape:,.0f} – {high_mape:,.0f} MAD",
                    delta=f"±{mape_err:,.0f} MAD",
                    delta_color="off",
                )
            with r2:
                st.metric(
                    f"Absolute Error Range (±{mae:,.0f} MAE)",
                    f"{low_mae:,.0f} – {high_mae:,.0f} MAD",
                    delta=f"±{mae:,.0f} MAD",
                    delta_color="off",
                )

            st.caption(
                f"RMSE interval (±{rmse:,.0f} MAD): {low_rmse:,.0f} – {high_rmse:,.0f} MAD"
            )

            st.divider()
            subset = ref["df"][(ref["df"]["Brand"] == matched_brand) & (ref["df"]["Model"] == matched_model)]
            st.subheader(f"Dataset Reference: {matched_brand} {matched_model}")
            s1, s2, s3 = st.columns(3)
            s1.metric("Listings in cars_full", f"{len(subset):,}")
            s2.metric("Median Price", f"{subset['Price'].median():,.0f} MAD")
            s3.metric("Min – Max", f"{subset['Price'].min():,.0f} – {subset['Price'].max():,.0f}")


if __name__ == "__main__":
    main()
