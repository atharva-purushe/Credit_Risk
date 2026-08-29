import pandas as pd
import numpy as np

def calculate_ecl(
    df,
    pd_col="PD",
    ead_amount=10000.0,
    lgd_unsecured=0.45,
    ccf=0.75
):
    """
    Computes Basel II/III Expected Credit Loss (ECL):
    ECL = PD * LGD * EAD
    
    Parameters:
    - ead_amount: Base credit line / outstanding balance ($ or INR)
    - lgd_unsecured: Loss Given Default for senior unsecured retail debt (Basel standard 45%)
    - ccf: Credit Conversion Factor for undrawn credit limits
    """
    df = df.copy()
    
    # If explicit revolving utilization is available, calculate dynamic EAD
    if "RevolvingUtilizationOfUnsecuredLines" in df.columns:
        # Drawn balance + undrawn portion * CCF
        util = df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 1.5)
        drawn = ead_amount * util.clip(0, 1.0)
        undrawn = ead_amount * (1.0 - util.clip(0, 1.0))
        df["EAD"] = drawn + (undrawn * ccf)
    else:
        df["EAD"] = ead_amount
        
    df["LGD"] = lgd_unsecured
    df["Expected_Loss"] = df[pd_col] * df["LGD"] * df["EAD"]
    
    # Basel II Standardized Risk-Weighted Asset (RWA) approximation for retail
    # Retail exposure standardized risk weight = 75%
    df["RWA"] = df["EAD"] * 0.75
    # Minimum Regulatory Capital requirement (Basel III 8.0% + Capital Conservation Buffer 2.5% = 10.5%)
    df["Regulatory_Capital_10.5pct"] = df["RWA"] * 0.105
    
    return df

def optimize_cutoff(
    y_true,
    y_prob,
    scores,
    loan_amount=10000,
    interest_rate=0.12,   # 12% APR yield on good loans
    lgd=0.45,             # 45% loss on default
    score_thresholds=None
):
    """
    Simulates financial profit & loss across various credit score approval thresholds.
    Finds the optimal business cutoff that maximizes net economic profit.
    """
    if score_thresholds is None:
        score_thresholds = np.arange(450, 750, 10)
        
    results = []
    n_total = len(y_true)
    
    revenue_per_good = loan_amount * interest_rate
    loss_per_bad = loan_amount * lgd
    
    for cutoff in score_thresholds:
        # Decision: Approve if Score >= Cutoff
        approved = (scores >= cutoff)
        n_approved = int(approved.sum())
        approval_rate = n_approved / n_total if n_total > 0 else 0
        
        # Outcomes among approved
        approved_defaults = int((approved & (y_true == 1)).sum())
        approved_goods = int((approved & (y_true == 0)).sum())
        
        approved_bad_rate = approved_defaults / n_approved if n_approved > 0 else 0
        
        # Financial PnL
        total_revenue = approved_goods * revenue_per_good
        total_loss = approved_defaults * loss_per_bad
        net_profit = total_revenue - total_loss
        
        results.append({
            "Score_Cutoff": cutoff,
            "Approval_Rate": approval_rate,
            "Approved_Count": n_approved,
            "Approved_Goods": approved_goods,
            "Approved_Defaults": approved_defaults,
            "Bad_Rate_Pct": approved_bad_rate * 100,
            "Total_Revenue": total_revenue,
            "Total_Credit_Loss": total_loss,
            "Net_Profit": net_profit
        })
        
    df_opt = pd.DataFrame(results)
    optimal_row = df_opt.loc[df_opt["Net_Profit"].idxmax()]
    return df_opt, optimal_row

def compute_psi(baseline_series, current_series, bins=10):
    """
    Calculates Population Stability Index (PSI) to detect distribution drift:
    PSI = sum( (Actual% - Expected%) * ln(Actual% / Expected%) )
    
    Standard Interpretation:
    - PSI < 0.10 : No significant shift (Stable)
    - 0.10 <= PSI < 0.25 : Moderate shift (Requires Monitoring)
    - PSI >= 0.25 : Significant shift (Model Retraining Required)
    """
    # Create quantile bins on baseline
    quantiles = np.linspace(0, 1, bins + 1)
    bin_edges = np.percentile(baseline_series, quantiles * 100)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    
    base_counts, _ = np.histogram(baseline_series, bins=bin_edges)
    curr_counts, _ = np.histogram(current_series, bins=bin_edges)
    
    base_pct = np.maximum(base_counts / len(baseline_series), 1e-4)
    curr_pct = np.maximum(curr_counts / len(current_series), 1e-4)
    
    psi_val = np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct))
    
    if psi_val < 0.10:
        status = "Stable (Green: < 0.10)"
    elif psi_val < 0.25:
        status = "Moderate Drift (Amber: 0.10 - 0.25)"
    else:
        status = "Significant Drift (Red: >= 0.25)"
        
    return psi_val, status
