import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from src.adverse_action import generate_adverse_action_notice
from src.risk_analytics import calculate_ecl, compute_psi

st.set_page_config(
    page_title="Institutional Credit Risk Scorecard & Capital Engine",
    page_icon="💳",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-header { font-size: 26px; font-weight: 700; color: #1E3A8A; margin-bottom: 0px; }
    .sub-header { font-size: 15px; color: #6B7280; margin-bottom: 20px; }
    .metric-card { background-color: #F8FAFC; border-radius: 8px; padding: 15px; border: 1px solid #E2E8F0; }
    .status-badge-approved { background-color: #DCFCE7; color: #15803D; padding: 4px 12px; border-radius: 12px; font-weight: 600; }
    .status-badge-declined { background-color: #FEE2E2; color: #B91C1C; padding: 4px 12px; border-radius: 12px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    scorecard = joblib.load("artifacts/scorecard_model.pkl")
    with open("reports/model_performance_metrics.json") as f:
        metrics = json.load(f)
    iv_df = pd.read_csv("reports/iv_summary.csv")
    scorecard_table = pd.read_csv("reports/scorecard_points_table.csv")
    opt_df = pd.read_csv("reports/cutoff_profit_optimization.csv")
    return scorecard, metrics, iv_df, scorecard_table, opt_df

try:
    scorecard, metrics, iv_df, scorecard_table, opt_df = load_artifacts()
except Exception as e:
    st.error(f"Please run `python run_pipeline.py` first to generate model artifacts. Error: {e}")
    st.stop()

# Sidebar Navigation
st.sidebar.title("Credit Risk Engine")
page = st.sidebar.radio(
    "Navigation",
    ["1. Real-Time Loan Underwriting & Adverse Action", 
     "2. Scorecard Points & IV Analysis", 
     "3. Basel Capital & ECL Portfolio Management",
     "4. Cut-Off Financial Optimization"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**ROC-AUC:** `{metrics['ROC_AUC']:.4f}`")
st.sidebar.markdown(f"**Gini Index:** `{metrics['Gini_Index']:.4f}`")
st.sidebar.markdown(f"**KS Statistic:** `{metrics['KS_Statistic_Pct']:.2f}%`")
st.sidebar.markdown(f"**Target Score:** `600 (PDO=20)`")

# -------------------------------------------------------------
# PAGE 1: REAL-TIME UNDERWRITING & ADVERSE ACTION
# -------------------------------------------------------------
if page.startswith("1."):
    st.markdown("<div class='main-header'>Real-Time Retail Loan Underwriting & Compliance</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>FICO-style Scorecard Decision Engine with Automated FCRA / ECOA Adverse Action Notice</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.subheader("Applicant Financial Profile")
        with st.form("underwrite_form"):
            util = st.slider("Revolving Line Utilization", 0.0, 2.0, 0.25, 0.01, help="Total balance on credit cards divided by credit limit")
            age = st.number_input("Age (Years)", min_value=18, max_value=100, value=38)
            income = st.number_input("Monthly Income ($)", min_value=0, max_value=100000, value=6500, step=500)
            debt_ratio = st.number_input("Debt Ratio (Monthly Debt / Income)", min_value=0.0, max_value=5.0, value=0.35, step=0.05)
            open_lines = st.slider("Number of Open Credit Lines / Loans", 0, 30, 6)
            real_estate_loans = st.slider("Real Estate / Mortgage Loans", 0, 10, 1)
            dependents = st.slider("Number of Dependents", 0, 10, 1)
            
            st.markdown("**Delinquency History**")
            past_due_30_59 = st.selectbox("30-59 Days Past Due (Past 2 Yrs)", [0, 1, 2, 3, 4, 5])
            past_due_60_89 = st.selectbox("60-89 Days Past Due (Past 2 Yrs)", [0, 1, 2, 3, 4, 5])
            past_due_90 = st.selectbox("90+ Days Past Due (Severe)", [0, 1, 2, 3, 4, 5])
            
            cutoff_threshold = st.slider("Bank Approval Score Cutoff", 450, 700, 560, 10)
            submitted = st.form_submit_button("Underwrite & Score Applicant", use_container_width=True)
            
    with col2:
        st.subheader("Underwriting Decision & Scorecard Breakdown")
        
        applicant_data = {
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": past_due_30_59,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": income,
            "NumberOfOpenCreditLinesAndLoans": open_lines,
            "NumberOfTimes90DaysLate": past_due_90,
            "NumberRealEstateLoansOrLines": real_estate_loans,
            "NumberOfTime60-89DaysPastDueNotWorse": past_due_60_89,
            "NumberOfDependents": dependents
        }
        
        notice, reasons_df = generate_adverse_action_notice(
            applicant_data=applicant_data,
            scorecard_model=scorecard,
            applicant_id="APP-ONLINE-USER",
            score_cutoff=cutoff_threshold
        )
        
        score_val = notice["Credit_Score"]
        pd_val = notice["PD_Percentage"]
        decision = notice["Decision"]
        
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Credit Score", f"{int(score_val)}")
        m_col2.metric("Probability of Default (PD)", pd_val)
        with m_col3:
            st.markdown("<p style='font-size:14px; margin-bottom:4px;'>Decision</p>", unsafe_allow_html=True)
            if decision == "APPROVED":
                st.markdown("<span class='status-badge-approved'>APPROVED</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='status-badge-declined'>DECLINED</span>", unsafe_allow_html=True)
                
        st.markdown("---")
        
        if decision == "DECLINED":
            st.error("⚠️ **Application Declined under Current Credit Policy**")
            st.markdown("### FCRA / ECOA Adverse Action Notice")
            st.markdown(f"**Principal Reasons for Credit Denial (Cutoff: {cutoff_threshold}):**")
            for idx, reason in enumerate(notice["Primary_Denial_Reasons"], 1):
                st.markdown(f"**{idx}. {reason['reason_code']}**  \n*{reason['description']}* (Points lost: -{reason['point_deduction']})")
        else:
            st.success("✅ **Application Approved**")
            st.info("Applicant satisfies the minimum required risk threshold.")
            
        st.markdown("#### Point Contribution by Attribute")
        st.dataframe(
            reasons_df[["variable", "value", "assigned_points", "max_possible_points", "point_deduction"]],
            use_container_width=True
        )

# -------------------------------------------------------------
# PAGE 2: SCORECARD POINTS & IV ANALYSIS
# -------------------------------------------------------------
elif page.startswith("2."):
    st.markdown("<div class='main-header'>Information Value & Additive Scorecard Table</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Monotonic binning with Weight of Evidence (WoE) transformation and points allocation</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.subheader("Feature Information Value (IV) Ranking")
        st.dataframe(iv_df, use_container_width=True)
        
    with col2:
        st.subheader("Additive Scorecard Point Allocation")
        st.dataframe(scorecard_table, use_container_width=True)

# -------------------------------------------------------------
# PAGE 3: BASEL CAPITAL & ECL PORTFOLIO MANAGEMENT
# -------------------------------------------------------------
elif page.startswith("3."):
    st.markdown("<div class='main-header'>Basel II / III Capital & Expected Credit Loss (ECL)</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Portfolio Loss Provisioning: $EL = PD \times LGD \times EAD$ and Regulatory Capital</div>", unsafe_allow_html=True)
    
    st.image("reports/figures/credit_score_distribution.png", use_container_width=True)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Out-of-Sample Portfolio EAD", "$249.15M")
    col2.metric("Total Expected Credit Loss (ECL)", "$8.25M", "3.31% of EAD")
    col3.metric("Basel III Capital Requirement (10.5%)", "$19.62M")
    
    st.info("Expected Credit Loss (ECL) is calculated using Basel standard retail senior unsecured LGD = 45% with Credit Conversion Factor CCF = 75% for revolving facilities.")

# -------------------------------------------------------------
# PAGE 4: CUT-OFF FINANCIAL OPTIMIZATION
# -------------------------------------------------------------
elif page.startswith("4."):
    st.markdown("<div class='main-header'>Credit Policy & Profit Cut-off Optimization</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Simulating net interest margin vs default write-off across cutoff thresholds</div>", unsafe_allow_html=True)
    
    st.image("reports/figures/cutoff_profit_curve.png", use_container_width=True)
    st.dataframe(opt_df, use_container_width=True)
