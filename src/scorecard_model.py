import pandas as pd
import numpy as np
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import ks_2samp
from optbinning import BinningProcess, Scorecard

def build_scorecard_model(
    variable_names,
    target_score=600,
    target_odds=19,     # 19:1 odds of Good vs Bad (5% PD)
    pdo=20,             # Points to Double the Odds
    max_n_bins=6,
    min_prebin_size=0.05,
    C=1.0,
    random_state=42
):
    """
    Constructs an institutional credit scorecard:
    - BinningProcess: optimal monotonic binning and WoE transformation.
    - LogisticRegression: clean linear model on WoE values.
    - Scorecard scaling: Maps log-odds to a points scale (600 points at 19:1 odds).
    """
    binning_process = BinningProcess(
        variable_names=variable_names,
        max_n_bins=max_n_bins,
        min_prebin_size=min_prebin_size
    )
    
    estimator = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=1000,
        random_state=random_state
    )
    
    scorecard = Scorecard(
        binning_process=binning_process,
        estimator=estimator,
        scaling_method="pdo_odds",
        scaling_method_params={
            "pdo": pdo,
            "odds": target_odds,
            "scorecard_points": target_score
        },
        intercept_based=True,
        reverse_scorecard=False
    )
    return binning_process, scorecard

def evaluate_credit_model(model, X_test, y_test):
    """
    Computes rigorous credit risk performance metrics:
    ROC-AUC, Gini, Kolmogorov-Smirnov (KS) statistic, Brier Score, and Population Default Rate.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    scores = model.score(X_test)
    
    auc = roc_auc_score(y_test, y_prob)
    gini = 2 * auc - 1
    brier = brier_score_loss(y_test, y_prob)
    
    # KS Statistic calculation
    probs_class0 = y_prob[y_test == 0]
    probs_class1 = y_prob[y_test == 1]
    ks_res = ks_2samp(probs_class0, probs_class1)
    ks_stat = ks_res.statistic * 100
    
    ks_interp = "Exceptional (> 50%)" if ks_stat > 50 else ("Good (40% - 50%)" if ks_stat >= 40 else "Moderate / Weak (< 40%)")
    
    metrics = {
        "ROC_AUC": float(auc),
        "Gini_Index": float(gini),
        "KS_Statistic_Pct": float(ks_stat),
        "KS_P_Value": float(ks_res.pvalue),
        "KS_Assessment": ks_interp,
        "Brier_Score": float(brier),
        "Mean_PD": float(y_prob.mean()),
        "Actual_Default_Rate": float(y_test.mean()),
        "Mean_Score": float(scores.mean()),
        "Median_Score": float(np.median(scores)),
        "Std_Score": float(scores.std()),
        "Min_Score": float(scores.min()),
        "Max_Score": float(scores.max())
    }
    return metrics, scores, y_prob
