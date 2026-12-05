"""Interactive Car Price Prediction prototype using the best B2 Ensemble model.

Run with:
    py -m streamlit run Car-Price-Prediction/app.py
"""
import difflib
import sys
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

matplotlib.use("Agg")

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analysis.shap_ensemble import compute_ensemble_shap
from src.preprocessing.full import (
    CONDITION_ORDER,
    FEATURE_COLUMNS,
    clean_brand,
    clean_model,
)
from src.shared.saved_models import fill_missing, load_bundle, predict_from_matrix

MODEL_PATH = ROOT_DIR / "saved_models" / "b2_ensemble" / "PR_GB_KR_MLP_stacking_ridge.joblib"
SHAP_BG_PATH = ROOT_DIR / "results" / "b2_ensemble" / "shap" / "pr_gb_kr_mlp" / "pr_gb_kr_mlp_shap_background.joblib"
SHAP_PATH = ROOT_DIR / "results" / "b2_ensemble" / "shap" / "pr_gb_kr_mlp" / "pr_gb_kr_mlp_shap_values.joblib"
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


@st.cache_resource(show_spinner="Loading ensemble SHAP background...")
def load_shap_background():
    if not SHAP_BG_PATH.exists():
        return None
    return joblib.load(SHAP_BG_PATH)


@st.cache_resource(show_spinner="Loading ensemble SHAP reference values...")
def load_shap_values():
    if not SHAP_PATH.exists():
        return None
    return joblib.load(SHAP_PATH)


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


def switch_to_results_tab():
    """Programmatically click the second Streamlit tab."""
    components.html(
        """
        <script>
        const tabs = window.parent.document.querySelectorAll('button[data-baseweb="tab"]');
        if (tabs.length > 1) {
            tabs[1].click();
        }
        </script>
        """,
        height=0,
    )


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
        st.caption(
            f"Reference dataset: `cars_full.csv` ({len(ref['df']):,} cars, "
            f"{len(ref['brand_counts'])} brands, {len(ref['all_models'])} models)"
        )

    tab_input, tab_results = st.tabs(["1. Car Details", "2. Prediction & SHAP Explanation"])

    # ---------------------------------------------------------
    # TAB 1: User Input
    # ---------------------------------------------------------
    with tab_input:
        col_left, col_right = st.columns([1.05, 1.0], gap="large")

        with col_left:
            st.subheader("1. Brand & Model")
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
                with st.expander(
                    f"View all {len(ref['brand_models'][matched_brand])} models for {matched_brand} in cars_full.csv"
                ):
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

        with col_right:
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

            equipment_amount = st.slider(
                "Equipment Amount (number of options)", min_value=1, max_value=15, value=5, step=1
            )

            st.divider()
            can_predict = matched_brand is not None and pair_valid
            if not can_predict:
                st.info("Enter a valid Brand and Model present in `cars_full.csv` to enable prediction.")

            predict_clicked = st.button(
                "Predict Car Price",
                type="primary",
                disabled=not can_predict,
                use_container_width=True,
            )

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

            with st.spinner("Running ensemble prediction and computing SHAP values..."):
                X_filled = fill_missing(bundle, row)
                X_proc = bundle["preprocessing"]["preprocessor"].transform(X_filled).astype("float32")
                pred_mad = float(predict_from_matrix(bundle, X_proc)[0])

                shap_bg = load_shap_background()
                df_local = None
                if shap_bg is not None:
                    X_proc_df = pd.DataFrame(X_proc, columns=bundle["feature_names"])
                    user_shap = compute_ensemble_shap(
                        bundle["model"], X_proc_df, shap_bg["bg_50"]
                    )
                    df_local = pd.DataFrame({
                        "Feature": X_proc_df.columns,
                        "SHAP": user_shap[0].values,
                    })
                    df_local["abs_SHAP"] = df_local["SHAP"].abs()
                    df_local = (
                        df_local.sort_values(by="abs_SHAP", ascending=False)
                        .head(10)
                        .sort_values(by="SHAP", ascending=True)
                    )

            subset = ref["df"][(ref["df"]["Brand"] == matched_brand) & (ref["df"]["Model"] == matched_model)]

            st.session_state["prediction_result"] = {
                "brand": matched_brand,
                "model": matched_model,
                "summary": f"{matched_brand} {matched_model} ({year}, {fuel}, {gearbox_label}, {effective_mileage:,} km)",
                "pred_mad": pred_mad,
                "subset_count": len(subset),
                "subset_median": float(subset["Price"].median()),
                "subset_min": float(subset["Price"].min()),
                "subset_max": float(subset["Price"].max()),
                "df_local": df_local,
            }
            switch_to_results_tab()

    # ---------------------------------------------------------
    # TAB 2: Prediction Results & SHAP
    # ---------------------------------------------------------
    with tab_results:
        res = st.session_state.get("prediction_result")
        if res is None:
            st.info(
                "No prediction yet. Enter your car details in the **1. Car Details** tab "
                "and click **Predict Car Price** to view the price estimate and SHAP explanation here."
            )
            return

        st.caption(f"Showing results for: **{res['summary']}**")

        pred_mad = res["pred_mad"]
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

        res_left, res_right = st.columns([1.0, 1.15], gap="large")

        with res_left:
            st.subheader("Price Prediction & Error Range")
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
            st.subheader(f"Dataset Reference: {res['brand']} {res['model']}")
            s1, s2, s3 = st.columns(3)
            s1.metric("Listings in cars_full", f"{res['subset_count']:,}")
            s2.metric("Median Price", f"{res['subset_median']:,.0f} MAD")
            s3.metric("Min – Max", f"{res['subset_min']:,.0f} – {res['subset_max']:,.0f}")

        with res_right:
            st.subheader("Top 10 Feature Impact (SHAP)")
            df_local = res["df_local"]
            if df_local is None:
                st.warning(
                    f"SHAP background file not found at `{SHAP_BG_PATH.relative_to(ROOT_DIR)}`. "
                    "Run `py -c \"from src.analysis.shap_ensemble import save_background_only; save_background_only()\"` to generate it."
                )
            else:
                st.caption(
                    "SHAP impact of the top 10 features for your entered car on the ensemble prediction "
                    "(positive = pushes price up, negative = pushes price down)."
                )

                # Red (#ff0051) = pushes price up (+), Blue (#008bfb) = pushes price down (-)
                colors = ["#ff0051" if val > 0 else "#008bfb" for val in df_local["SHAP"]]

                fig, ax = plt.subplots(figsize=(9, 5))
                bars = ax.barh(df_local["Feature"], df_local["SHAP"], color=colors)
                ax.axvline(0, color="black", linewidth=0.8)

                max_abs = df_local["abs_SHAP"].max()
                pad = max_abs * 0.020 if max_abs > 0 else 0.01
                ax.set_xlim(-(max_abs + pad * 8), max_abs + pad * 8)

                for bar, val in zip(bars, df_local["SHAP"]):
                    x_pos = val + pad if val >= 0 else val - pad
                    ha = "left" if val >= 0 else "right"
                    ax.text(
                        x_pos,
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:+.4f}",
                        va="center",
                        ha=ha,
                        fontsize=9,
                        color="#ff0051" if val > 0 else "#008bfb",
                        fontweight="bold",
                    )

                ax.set_xlabel("SHAP value (impact on log-price)")
                ax.set_title("Local Feature Importance (Top 10) — Your Car")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)


if __name__ == "__main__":
    main()
