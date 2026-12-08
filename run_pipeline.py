import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.preprocess_woe import load_and_split_data, compute_iv_summary
from src.scorecard_model import build_scorecard_model, evaluate_credit_model
from src.risk_analytics import calculate_ecl, optimize_cutoff, compute_psi
from src.adverse_action import generate_adverse_action_notice

def run_pipeline():
    print("=" * 70)
    print("STARTING END-TO-END CREDIT RISK SCORECARD & CAPITAL PIPELINE")
    print("=" * 70)
    
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)
    
    # 1. Load Data & Prevent Leakage
    data_path = "Data/cs-training.csv"
    X_train, X_test, y_train, y_test = load_and_split_data(data_path=data_path, test_size=0.2, random_state=42)
    feature_names = list(X_train.columns)
    
    # 2. Build and Fit Scorecard (Binning + WoE + Logistic Regression + PDO Scaling)
    print("\n[Step 1/6] Fitting Optimal Binning and Scorecard (Target Score=600, PDO=20, Target Odds=19:1)...")
    binning_process, scorecard = build_scorecard_model(
        variable_names=feature_names,
        target_score=600,
        target_odds=19,
        pdo=20,
        max_n_bins=6,
        min_prebin_size=0.05
    )
    binning_process.fit(X_train, y_train)
    scorecard.fit(X_train, y_train)
    
    print("Saving fitted scorecard model and binning process...")
    joblib.dump(scorecard, "artifacts/scorecard_model.pkl")
    joblib.dump(binning_process, "artifacts/binning_process.pkl")
    
    # 3. Save Scorecard Points Table & IV Summary
    print("\n[Step 2/6] Generating Information Value (IV) and Scorecard Points Table...")
    iv_df = compute_iv_summary(binning_process)
    iv_df.to_csv("reports/iv_summary.csv", index=False)
    
    scorecard_table = scorecard.table(style="summary")
    scorecard_table.to_csv("reports/scorecard_points_table.csv", index=False)
    
    print("\n--- TOP INFORMATION VALUE (IV) FEATURES ---")
    print(iv_df[["name", "iv", "Predictive_Power"]].to_string(index=False))
    
    # 4. Model Evaluation (ROC-AUC, Gini, KS Stat, Brier)
    print("\n[Step 3/6] Evaluating Model Performance on Out-of-Sample Test Set...")
    metrics, test_scores, test_pd = evaluate_credit_model(scorecard, X_test, y_test)
    
    print(f"ROC-AUC Score    : {metrics['ROC_AUC']:.4f}")
    print(f"Gini Index      : {metrics['Gini_Index']:.4f}")
    print(f"KS Statistic    : {metrics['KS_Statistic_Pct']:.2f}% ({metrics['KS_Assessment']})")
    print(f"Brier Score     : {metrics['Brier_Score']:.4f}")
    print(f"Score Range     : [{metrics['Min_Score']:.0f} - {metrics['Max_Score']:.0f}] (Mean: {metrics['Mean_Score']:.1f}, Median: {metrics['Median_Score']:.1f})")
    
    with open("reports/model_performance_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    # 5. Expected Credit Loss (ECL) & Basel Capital Allocation
    print("\n[Step 4/6] Computing Basel II/III Expected Credit Loss (ECL) and Regulatory Capital...")
    test_df_portfolio = X_test.copy()
    test_df_portfolio["SeriousDlqin2yrs"] = y_test
    test_df_portfolio["PD"] = test_pd
    test_df_portfolio["Credit_Score"] = np.round(test_scores).astype(int)
    
    portfolio_ecl = calculate_ecl(test_df_portfolio, pd_col="PD", ead_amount=10000.0, lgd_unsecured=0.45)
    portfolio_ecl.to_csv("reports/portfolio_ecl_assessment.csv", index=True)
    
    total_ead = portfolio_ecl["EAD"].sum()
    total_ecl = portfolio_ecl["Expected_Loss"].sum()
    total_reg_cap = portfolio_ecl["Regulatory_Capital_10.5pct"].sum()
    
    print(f"Portfolio Total EAD       : ${total_ead:,.2f}")
    print(f"Expected Credit Loss (ECL): ${total_ecl:,.2f} ({total_ecl / total_ead:.2%} of EAD)")
    print(f"Basel III Capital (10.5%) : ${total_reg_cap:,.2f}")
    
    # 6. Cut-off Profit Optimization
    print("\n[Step 5/6] Choosing cutoff on a validation split, then evaluating on test...")
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
    )
    _, selector = build_scorecard_model(variable_names=feature_names)
    selector.fit(X_fit, y_fit)
    money = dict(loan_amount=10000, interest_rate=0.12, lgd=0.45)
    _, chosen = optimize_cutoff(
        y_true=y_val.values, y_prob=selector.predict_proba(X_val)[:, 1],
        scores=selector.score(X_val), **money
    )
    cutoff = chosen["Score_Cutoff"]

    opt_df, _ = optimize_cutoff(y_true=y_test.values, y_prob=test_pd, scores=test_scores, **money)
    opt_df.to_csv("reports/cutoff_profit_optimization.csv", index=False)
    optimal_row = opt_df.loc[opt_df["Score_Cutoff"] == cutoff].iloc[0]
    approve_all = opt_df.iloc[0]["Net_Profit"]
    summary = {
        "cutoff_chosen_on_validation": int(cutoff),
        "test_approval_rate": float(optimal_row["Approval_Rate"]),
        "test_bad_rate_pct": float(optimal_row["Bad_Rate_Pct"]),
        "test_net_profit": float(optimal_row["Net_Profit"]),
        "uplift_vs_approve_all": float(optimal_row["Net_Profit"] - approve_all),
        "assumptions": money,
    }
    with open("reports/cutoff_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
    print(json.dumps(summary, indent=4))

    # 7. Population Stability Index (PSI) Validation (Train vs Test Baseline)
    print("\n[Step 6/6] Computing Population Stability Index (PSI) & Generating Charts...")
    train_scores = scorecard.score(X_train)
    psi_val, psi_status = compute_psi(train_scores, test_scores)
    print(f"Scorecard PSI (Train vs Test): {psi_val:.4f} -> {psi_status}")
    
    # Generate Visual Artifacts
    sns.set_theme(style="whitegrid")
    
    # Figure 1: Score Distribution by Actual Default Status
    plt.figure(figsize=(10, 5))
    sns.histplot(x=test_scores[y_test == 0], color="forestgreen", label="Non-Default (Good)", stat="density", bins=40, alpha=0.6)
    sns.histplot(x=test_scores[y_test == 1], color="crimson", label="Default (Bad)", stat="density", bins=40, alpha=0.6)
    plt.axvline(optimal_row["Score_Cutoff"], color="black", linestyle="--", linewidth=2, label=f"Selected Cutoff ({optimal_row['Score_Cutoff']:.0f})")
    plt.title("Credit Score Distribution by Default Status (FICO-style Scale)", fontsize=13, fontweight="bold")
    plt.xlabel("Credit Score (PDO=20, Target=600)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/credit_score_distribution.png", dpi=300)
    plt.close()
    
    # Figure 2: Cut-off Profit Optimization Curve
    plt.figure(figsize=(10, 5))
    plt.plot(opt_df["Score_Cutoff"], opt_df["Net_Profit"] / 1e6, color="royalblue", linewidth=2.5, label="Net Portfolio Profit ($M)")
    plt.axvline(optimal_row["Score_Cutoff"], color="crimson", linestyle="--", label=f"Cutoff chosen on validation @ {optimal_row['Score_Cutoff']:.0f}")
    plt.title("Credit Policy Threshold vs Net Portfolio Profit", fontsize=13, fontweight="bold")
    plt.xlabel("Credit Score Cut-off Threshold")
    plt.ylabel("Net Profit ($ Millions)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/cutoff_profit_curve.png", dpi=300)
    plt.close()
    
    # Save a sample Adverse Action Notice for verification
    sample_declined = X_test[test_scores < optimal_row["Score_Cutoff"]].iloc[0]
    notice, reasons_df = generate_adverse_action_notice(
        applicant_data=sample_declined,
        scorecard_model=scorecard,
        applicant_id="SAMPLE-DECLINED-001",
        score_cutoff=optimal_row["Score_Cutoff"]
    )
    with open("reports/sample_adverse_action_notice.json", "w") as f:
        json.dump(notice, f, indent=4)
        
    print("\n" + "=" * 70)
    print("PIPELINE EXECUTION COMPLETE. ALL ARTIFACTS AND REPORTS GENERATED SUCCESSFULLY.")
    print("=" * 70)

if __name__ == "__main__":
    run_pipeline()
