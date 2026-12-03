"""Ensemble of the tuned linear models (Polynomial Regression, Huber): Ridge stacking and optimal weighted blend.
See src/shared/stacking.py. Results: results/b2_ensemble/PR_HUBER_*."""
import sys
from functools import partial
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.shared.core_utils import n_numeric_columns
from src.shared.stacking import BASE_STAGE, STAGE, sklearn_learner, stack_and_blend
from src.shared.stages import load_data
from src.tuned_models.run_linear import BEST_PARAMS, build_model


def main():
    split = load_data(STAGE)
    n_numeric = n_numeric_columns(split)
    learners = {name: sklearn_learner(partial(build_model, name, BEST_PARAMS[BASE_STAGE][name], n_numeric))
                for name in ("Polynomial Regression", "Huber")}
    stack_and_blend(split, learners, "PR_HUBER", "Ensemble (Polynomial Regression + Huber)")


if __name__ == "__main__":
    main()
