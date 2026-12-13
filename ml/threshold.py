"""Find the minimum-cost threshold on out-of-fold training probabilities."""

import numpy as np
import pandas as pd

from ml.metrics import THRESHOLD_GRID

COST_FN = 5
COST_FP = 1


def select_threshold(y: pd.Series, probabilities: np.ndarray) -> tuple[float, pd.DataFrame]:
    sweep = []
    for threshold in THRESHOLD_GRID:
        prediction = probabilities >= threshold
        fn = int(((y == 1) & ~prediction).sum())
        fp = int(((y == 0) & prediction).sum())
        sweep.append(
            {
                "threshold": threshold,
                "false_negatives": fn,
                "false_positives": fp,
                "cost": COST_FN * fn + COST_FP * fp,
            }
        )
    results = pd.DataFrame(sweep)
    return float(results.loc[results["cost"].idxmin(), "threshold"]), results
