"""SHAP feature importance for the best B2 4-model ensemble (PR + GB + KR + MLP Stacking Ridge) on cars_full.

Uses Shapley linearity over the Ridge meta-learner:
  SHAP(ensemble) = w_GB * TreeExplainer(GB) + PermutationExplainer(w_PR * PR + w_MLP * MLP) + PermutationExplainer(w_KR * KR)
with GPU acceleration for MLP and KernelRegressor when CUDA is available.

Output: results/b2_ensemble/shap/pr_gb_kr_mlp/
  - pr_gb_kr_mlp_shap_bar.png
  - pr_gb_kr_mlp_shap_beeswarm.png
  - pr_gb_kr_mlp_shap_importance.csv
  - pr_gb_kr_mlp_shap_values.joblib
"""
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

matplotlib.use("Agg")

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.shared.core_utils import RANDOM_STATE
from src.shared.saved_models import load_bundle
from src.shared.stages import load_data

STAGE_KEY = "b2_ensemble"
MODEL_KEY = "pr_gb_kr_mlp"
MODEL_TITLE = "Ensemble (PR + GB + KR + MLP Stacking Ridge)"
MODEL_PATH = ROOT_DIR / "saved_models" / STAGE_KEY / "PR_GB_KR_MLP_stacking_ridge.joblib"
OUT_DIR = ROOT_DIR / "results" / STAGE_KEY / "shap" / MODEL_KEY
BG_PATH = OUT_DIR / f"{MODEL_KEY}_shap_background.joblib"


def compute_ensemble_shap(
    ensemble,
    X_eval_df: pd.DataFrame,
    bg_50: pd.DataFrame,
) -> shap.Explanation:
    """Compute SHAP values for an EnsembleModel (PR + GB + KR + MLP Stacking Ridge) via Ridge linearity."""
    feature_names = list(X_eval_df.columns)
    n_eval = len(X_eval_df)

    w = ensemble.meta_ridge.coef_
    intercept = float(ensemble.meta_ridge.intercept_)
    min_evals = 2 * len(feature_names) + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Gradient Boosting via TreeExplainer (averaged over folds)
    gb_values = np.zeros((n_eval, len(feature_names)), dtype=np.float64)
    gb_base = np.zeros(n_eval, dtype=np.float64)
    for fold in ensemble.fold_models:
        gb = fold[1][0]
        exp_gb = shap.TreeExplainer(gb, data=bg_50, feature_perturbation="interventional", model_output="raw")
        sv_gb = exp_gb(X_eval_df, check_additivity=False)
        gb_values += sv_gb.values
        gb_base += np.asarray(sv_gb.base_values).ravel()
    gb_values = w[1] * (gb_values / len(ensemble.fold_models))
    gb_base = w[1] * (gb_base / len(ensemble.fold_models))

    # 2. Polynomial Regression + MLP via PermutationExplainer
    prs = [fold[0][0] for fold in ensemble.fold_models]
    mlps = [fold[3][0].to(device).eval() for fold in ensemble.fold_models]

    def pr_mlp_fn(X_batch):
        arr = np.asarray(X_batch, dtype=np.float32)
        pr_pred = np.mean([pr.predict(arr) for pr in prs], axis=0)
        with torch.no_grad():
            xt = torch.as_tensor(arr, device=device)
            mlp_pred = np.mean([
                np.concatenate([m(xt[i:i + 2048]).cpu().numpy().ravel() for i in range(0, len(xt), 2048)])
                for m in mlps
            ], axis=0)
        return w[0] * pr_pred + w[3] * mlp_pred

    sv_pm = shap.Explainer(pr_mlp_fn, bg_50)(X_eval_df, max_evals=min_evals)

    # 3. Kernel Regression via PermutationExplainer (GPU-accelerated when CUDA is available)
    if device.type == "cuda":
        kr_folds = [
            (
                torch.as_tensor(fold[2][0].X_, dtype=torch.float32, device=device),
                torch.as_tensor(fold[2][0].y_, dtype=torch.float32, device=device),
                float(fold[2][0].params["bandwidth_factor"]),
                int(fold[2][0].params["bandwidth_k"]),
                float(fold[2][0].scale_),
            )
            for fold in ensemble.fold_models
        ]

        def kr_fn(X_batch):
            Xt = torch.as_tensor(np.asarray(X_batch, dtype=np.float32), device=device)
            total_pred = np.zeros(len(Xt), dtype=np.float32)
            for X_fit, y_fit, factor, k, scale in kr_folds:
                out = []
                for i in range(0, len(Xt), 128):
                    xb = Xt[i:i + 128]
                    D = torch.cdist(xb, X_fit, p=1.0)
                    kth = torch.kthvalue(D, k, dim=1, keepdim=True).values
                    h = torch.where(kth > 0, factor * kth, factor * scale)
                    d0 = D.min(dim=1, keepdim=True).values
                    W = torch.exp(-0.5 * (D * D - d0 * d0) / (h * h))
                    tot = W.sum(dim=1)
                    pred = (W @ y_fit) / torch.where(tot > 0, tot, 1.0)
                    out.append(pred.cpu().numpy())
                total_pred += np.concatenate(out)
            return w[2] * (total_pred / len(kr_folds))
    else:
        krs = [fold[2][0] for fold in ensemble.fold_models]

        def kr_fn(X_batch):
            arr = np.asarray(X_batch, dtype=np.float32)
            return w[2] * np.mean([kr.predict(arr) for kr in krs], axis=0)

    sv_kr = shap.Explainer(kr_fn, bg_50)(X_eval_df, max_evals=min_evals)

    combined_values = gb_values + sv_pm.values + sv_kr.values
    combined_base = intercept + gb_base + np.asarray(sv_pm.base_values).ravel() + np.asarray(sv_kr.base_values).ravel()
    return shap.Explanation(
        values=combined_values,
        base_values=combined_base,
        data=X_eval_df.values,
        feature_names=feature_names,
    )


def save_background_only() -> Path:
    """Save the SHAP background DataFrame so app.py can explain user inputs without loading cars_full."""
    split = load_data(STAGE_KEY)
    feature_names = list(split.feature_names)
    X_train_df = pd.DataFrame(split.X_train, columns=feature_names)
    bg_50 = shap.sample(X_train_df, 50, random_state=RANDOM_STATE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"bg_50": bg_50, "feature_names": feature_names}, BG_PATH, compress=3)
    print(f"Saved SHAP background: {BG_PATH.relative_to(ROOT_DIR)} ({BG_PATH.stat().st_size / 1e3:.1f} KB)")
    return BG_PATH


def run_ensemble_shap(eval_sample_size: int = 50) -> None:
    t_total = time.perf_counter()

    print(f"[1/4] Loading ensemble bundle from {MODEL_PATH.relative_to(ROOT_DIR)} ...")
    bundle = load_bundle(MODEL_PATH)
    ensemble = bundle["model"]
    w = ensemble.meta_ridge.coef_
    intercept = float(ensemble.meta_ridge.intercept_)

    print(f"[2/4] Loading data ({STAGE_KEY} / cars_full) ...")
    split = load_data(STAGE_KEY)
    feature_names = list(split.feature_names)
    X_train_df = pd.DataFrame(split.X_train, columns=feature_names)
    X_test_df = pd.DataFrame(split.X_test, columns=feature_names)

    n_eval = min(eval_sample_size, len(X_test_df))
    X_test_sample = X_test_df.sample(n=n_eval, random_state=RANDOM_STATE)
    bg_50 = shap.sample(X_train_df, 50, random_state=RANDOM_STATE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"bg_50": bg_50, "feature_names": feature_names}, BG_PATH, compress=3)

    print(f"      Features: {len(feature_names)} | Eval samples: {n_eval}")
    print("\n[3/4] Computing SHAP values (decomposed by Ridge linearity) ...")
    shap_values = compute_ensemble_shap(ensemble, X_test_sample, bg_50)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n[4/4] Saving outputs to {OUT_DIR.relative_to(ROOT_DIR)} ...")

    # Bar plot
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.bar(shap_values, max_display=20, show=False, ax=ax)
    ax.set_title(f"SHAP Feature Importance (bar) — {MODEL_TITLE}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{MODEL_KEY}_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Beeswarm plot
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.beeswarm(shap_values, max_display=20, show=False, ax=ax, plot_size=None)
    ax.set_title(f"SHAP Beeswarm — {MODEL_TITLE}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{MODEL_KEY}_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Importance CSV
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Mean |SHAP|": mean_abs_shap})
        .sort_values("Mean |SHAP|", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.index += 1
    importance_df.index.name = "Rank"
    importance_df.to_csv(OUT_DIR / f"{MODEL_KEY}_shap_importance.csv")

    # Joblib SHAP values
    shap_joblib_path = OUT_DIR / f"{MODEL_KEY}_shap_values.joblib"
    joblib.dump(shap_values, shap_joblib_path, compress=3)
    print(f"  Saved: {shap_joblib_path.relative_to(ROOT_DIR)} ({shap_joblib_path.stat().st_size / 1e6:.2f} MB)")

    print(f"\nDone in {time.perf_counter() - t_total:.1f}s! Top-10 features by mean |SHAP|:")
    print(importance_df.head(10).to_string())


if __name__ == "__main__":
    run_ensemble_shap()
