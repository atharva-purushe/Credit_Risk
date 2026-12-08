import pandas as pd
import numpy as np

# Standard human-readable reason mapping for adverse action notices modelled on US ECOA / FCRA
FEATURE_REASON_MAP = {
    "RevolvingUtilizationOfUnsecuredLines": {
        "title": "High Proportion of Balances to Credit Limits",
        "description": "Revolving credit line balance utilization is elevated relative to limits."
    },
    "age": {
        "title": "Length of Credit History / Age Category",
        "description": "Credit history length or age profile associated with elevated risk segment."
    },
    "NumberOfTime30-59DaysPastDueNotWorse": {
        "title": "Recent Delinquency (30-59 Days)",
        "description": "Number of times payments were 30-59 days past due."
    },
    "DebtRatio": {
        "title": "High Debt-to-Income / Monthly Burden",
        "description": "Monthly debt payments and living costs represent a high proportion of gross income."
    },
    "MonthlyIncome": {
        "title": "Insufficient Monthly Income Level",
        "description": "Reported monthly income does not satisfy minimum cash-flow thresholds."
    },
    "NumberOfOpenCreditLinesAndLoans": {
        "title": "Number of Active Credit Facilities",
        "description": "Too few or unbalanced mix of open credit lines and instalment loans."
    },
    "NumberOfTimes90DaysLate": {
        "title": "Severe Historical Delinquency (90+ Days)",
        "description": "Records of accounts reaching 90 days or more delinquent."
    },
    "NumberRealEstateLoansOrLines": {
        "title": "Mortgage / Real Estate Debt Exposure",
        "description": "Number or concentration of real estate loans."
    },
    "NumberOfTime60-89DaysPastDueNotWorse": {
        "title": "Moderate Historical Delinquency (60-89 Days)",
        "description": "Number of times payments were 60-89 days past due."
    },
    "NumberOfDependents": {
        "title": "Household Expense to Income Ratio",
        "description": "High number of financial dependents relative to disposable income."
    }
}

def generate_adverse_action_notice(
    applicant_data,
    scorecard_model,
    applicant_id="APP-001",
    score_cutoff=560,
    top_n=4
):
    """
    Generates an illustrative adverse action notice. Not reviewed for legal compliance.
    Identifies the top N risk factors that caused point deductions on the scorecard.
    """
    if isinstance(applicant_data, pd.Series):
        df_single = applicant_data.to_frame().T
    elif isinstance(applicant_data, dict):
        df_single = pd.DataFrame([applicant_data])
    else:
        df_single = applicant_data.copy()
        
    score = float(scorecard_model.score(df_single)[0])
    pd_val = float(scorecard_model.predict_proba(df_single)[0, 1])
    decision = "APPROVED" if score >= score_cutoff else "DECLINED"
    
    scorecard_df = scorecard_model.table()
    
    var_col = "Variable" if "Variable" in scorecard_df.columns else "variable"
    pts_col = "Points" if "Points" in scorecard_df.columns else "points"
    
    variables = [v for v in scorecard_df[var_col].unique() if v not in ["Intercept", None, "system"]]
    
    reasons = []
    
    for var in variables:
        var_table = scorecard_df[scorecard_df[var_col] == var]
        max_pts = var_table[pts_col].max()
        
        val = df_single[var].iloc[0] if var in df_single.columns else np.nan
        
        try:
            bin_obj = scorecard_model.binning_process.get_binned_variable(var)
            # transform returns array of bin indices
            bin_indices = bin_obj.transform([val], metric="indices")
            bin_idx = bin_indices[0]
            if bin_idx < len(var_table):
                assigned_pts = var_table.iloc[bin_idx][pts_col]
            else:
                assigned_pts = var_table[pts_col].min()
        except Exception:
            assigned_pts = var_table[pts_col].min()
            
        penalty = max_pts - assigned_pts
        info = FEATURE_REASON_MAP.get(var, {
            "title": f"Factor: {var}",
            "description": f"Value on {var} lowered the credit assessment score."
        })
        
        reasons.append({
            "variable": var,
            "value": float(val) if pd.notna(val) else None,
            "assigned_points": round(float(assigned_pts), 1),
            "max_possible_points": round(float(max_pts), 1),
            "point_deduction": round(float(penalty), 1),
            "reason_code": info["title"],
            "description": info["description"]
        })
        
    reasons_df = pd.DataFrame(reasons).sort_values(by="point_deduction", ascending=False).reset_index(drop=True)
    top_reasons = reasons_df.head(top_n).to_dict(orient="records")
    
    notice = {
        "Applicant_ID": applicant_id,
        "Credit_Score": round(score, 0),
        "PD_Percentage": f"{pd_val * 100:.2f}%",
        "Score_Threshold": score_cutoff,
        "Decision": decision,
        "Adverse_Action_Required": (decision == "DECLINED"),
        "Primary_Denial_Reasons": top_reasons if decision == "DECLINED" else []
    }
    
    return notice, reasons_df
