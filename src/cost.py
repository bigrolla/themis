"""Asymmetric cost matrix and cost-based decision threshold for Themis.

Cost model (per loan/credit line i, in the dataset's native currency, NT$):

  FN cost_i (approve a customer who defaults) = LGD * LIMIT_BAL_i
  FP cost_i (reject a customer who would not have defaulted) = MARGIN_RATE * LIMIT_BAL_i
  TP / TN cost = 0

LIMIT_BAL is used as the exposure-at-default (EAD) proxy: it's the bank's
maximum committed exposure on the line, which is the standard conservative
EAD assumption for revolving credit when the actual drawn balance at the
moment of default isn't observable ahead of time.

LGD (loss given default) = 0.70 is a standard unsecured-revolving-credit
assumption (Basel unsecured retail LGD benchmarks commonly fall in the
45-85% range; 70% is a reasonable, defensible midpoint-to-conservative pick
for unsecured card debt with no collateral).

MARGIN_RATE = 0.05 approximates the bank's forgone annual net interest
margin on a good account that gets wrongly rejected.

Both costs scale linearly with LIMIT_BAL, so their *ratio* is constant
across every instance: FP_cost_i / (FP_cost_i + FN_cost_i) = MARGIN_RATE /
(MARGIN_RATE + LGD), independent of i. That means the theoretically optimal
decision threshold (Elkan 2001: p* = C_FP / (C_FP + C_FN)) is the same
single number for every applicant even though the dollar costs vary by
exposure size -- so a single global threshold is not an approximation here,
it's exact under this cost model.
"""
import numpy as np
import pandas as pd

LGD = 0.70
MARGIN_RATE = 0.05

OPTIMAL_THRESHOLD_ANALYTIC = MARGIN_RATE / (MARGIN_RATE + LGD)


def expected_cost(y_true: np.ndarray, y_pred: np.ndarray, limit_bal: np.ndarray) -> float:
    """Total dollar cost of a set of accept/reject decisions."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    limit_bal = np.asarray(limit_bal)

    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)

    fn_cost = (LGD * limit_bal[fn_mask]).sum()
    fp_cost = (MARGIN_RATE * limit_bal[fp_mask]).sum()
    return fn_cost + fp_cost


def cost_curve(y_true: np.ndarray, y_prob: np.ndarray, limit_bal: np.ndarray, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 201)

    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        cost = expected_cost(y_true, y_pred, limit_bal)
        rows.append({"threshold": t, "expected_cost": cost})
    return pd.DataFrame(rows)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, limit_bal: np.ndarray, thresholds=None):
    curve = cost_curve(y_true, y_prob, limit_bal, thresholds)
    best_row = curve.loc[curve["expected_cost"].idxmin()]
    return float(best_row["threshold"]), float(best_row["expected_cost"]), curve
