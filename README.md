# Credit Risk Scorecard & Basel Capital Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Framework](https://img.shields.io/badge/Basel_II%2FIII-Capital_Framework-purple.svg)](https://www.bis.org/bcbs/)

An end-to-end **credit risk scorecard, expected credit loss and underwriting decision** project on a public retail credit dataset (150,000 records). 

It covers a stratified train/test split, monotonic Weight of Evidence (WoE) binning, Points-to-Double-the-Odds (PDO) scaling, cutoff selection on a validation split, illustrative adverse action notices and a Streamlit app. It is a learning project and has not been reviewed for regulatory compliance.

---

## 🏛️ Executive Summary & Key Metrics

| Metric | Result | Benchmark / Industry Standard | Assessment |
|---|---|---|---|
| **ROC-AUC** | **0.8585** | $0.75 - 0.85$ (Retail Credit) | **Strong Discriminatory Power** |
| **Gini Coefficient ($2 \times AUC - 1$)** | **0.7170** | $> 0.60$ | **Top Tier Separation** |
| **Kolmogorov-Smirnov (KS) Stat** | **56.33%** | $> 40.0\%$ (Industry Standard) | **Exceptional Class Separation** |
| **Brier Calibration Score** | **0.0504** | $\to 0.0$ | **Well-Calibrated Default Probs** |
| **Train/test PSI** | **0.0004** | $< 0.10$ | Confirms the random split is balanced; not a test of drift over time |
| **Cutoff (chosen on validation)** | **560 pts** | Observed scores 455 - 658 | **91.6% test approval @ 3.69% bad rate** |
| **Simulated test net profit** | **$27.20M** | 30,000 test loans | **+$2.6M vs approving all** |

---

## ⚙️ Architecture & Methodology

```
                                CREDIT RISK MODELING PIPELINE
                                
  [ Raw Data Ingestion ] ──────► [ Leak-Free Stratified Split ]
                                            │
                                            ▼
                             [ Optimal Monotonic WoE Binning ]
                                 - Coarse classing
                                 - Missing value binning
                                 - Monotonic trend constraints
                                            │
                                            ▼
                             [ Logistic Regression Calibration ]
                                 - Log-odds parameter estimation
                                            │
                                            ▼
                             [ Points-to-Double-the-Odds (PDO) ]
                                 - Target: 600 pts @ 19:1 Odds (5% PD)
                                 - Scaling Factor: PDO = 20
                                 - Additive score point allocation
                                            │
               ┌────────────────────────────┼───────────────────────────┐
               ▼                            ▼                           ▼
    [ Basel II/III Capital ]      [ Adverse Action Engine ]   [ Cut-off Optimization ]
    - $EL = PD \times LGD \times EAD$  - Modelled on ECOA/FCRA    - Net Interest Margin vs Loss
    - RWA & Tier 1 Capital        - Top 4 denial factors      - Profit-maximizing score
```

### 1. Monotonic Weight of Evidence (WoE) & Information Value (IV)
Rather than raw standard scaling, features undergo monotonic optimal binning to maximize the Information Value:
$$\text{WoE}_i = \ln \left( \frac{\% \text{ Non-Events}_i}{\% \text{ Events}_i} \right), \quad \text{IV} = \sum_{i=1}^k \left( \% \text{ Non-Events}_i - \% \text{ Events}_i \right) \times \text{WoE}_i$$

* **Top Predictive Feature:** `RevolvingUtilizationOfUnsecuredLines` ($\text{IV} = 1.1058$)
* **Top Delinquency Indicator:** `NumberOfTimes90DaysLate` ($\text{IV} = 0.8444$)

### 2. Standard Scorecard Scaling (PDO Methodology)
Maps logistic regression log-odds directly into an integer additive scorecard:
$$\text{Score} = \text{Offset} - \text{Factor} \times \ln(\text{Odds})$$
$$\text{Factor} = \frac{\text{PDO}}{\ln(2)}, \quad \text{Offset} = \text{Target Score} - \text{Factor} \times \ln(\text{Target Odds})$$

### 3. Basel II/III Expected Credit Loss (ECL) & Capital Requirement
For each retail credit account:
$$\text{Expected Loss (ECL)} = PD \times LGD \times EAD$$
$$\text{EAD} = \text{Drawn Balance} + (\text{Undrawn Limit} \times CCF)$$
$$\text{Regulatory Capital Requirement (10.5\%)} = \text{EAD} \times 75\% \text{ (Standardized RWA)} \times 10.5\%$$

### 4. Illustrative Adverse Action Notices
Under US Equal Credit Opportunity Act (ECOA) & Fair Credit Reporting Act (FCRA), lenders must deliver the principal reasons for credit rejection. The automated engine decomposes individual applicant points against the maximum achievable score per attribute to identify the top 4 denial reasons.

---

## 📊 Visual Performance & Optimization

### Credit Score Distribution by Default Status
![Score Distribution](reports/figures/credit_score_distribution.png)

### Credit Policy Cutoff vs Net Portfolio Profit
![Cutoff Curve](reports/figures/cutoff_profit_curve.png)

---

## 🚀 Quickstart & Reproduction

### 1. Installation
```bash
git clone https://github.com/atharva-purushe/Credit_Risk.git
cd Credit_Risk
pip install -r requirements.txt
```

### 2. Run the Full Model Pipeline
Executes train/test splitting, WoE binning, scorecard fitting, Basel ECL calculation, cutoff optimization, and generates all artifact reports:
```bash
python run_pipeline.py
```

### 3. Launch the Interactive Streamlit Web Application
```bash
streamlit run app.py
```

---

## 📁 Repository Structure

```
Credit_Risk/
├── Data/
│   └── cs-training.csv                   # Raw credit risk dataset
├── src/
│   ├── preprocess_woe.py                 # Monotonic WoE binning & IV calculation
│   ├── scorecard_model.py                # Scorecard estimator & model evaluation
│   ├── risk_analytics.py                 # Basel ECL, Cutoff Optimizer & PSI drift
│   └── adverse_action.py                 # FCRA / ECOA Adverse Action Notice Engine
├── artifacts/                            # Serialized models & binning transformers
│   ├── scorecard_model.pkl
│   └── binning_process.pkl
├── reports/                              # Quantitative audits and export tables
│   ├── figures/                          # Performance & optimization curves
│   ├── iv_summary.csv                    # Feature Information Value breakdown
│   ├── scorecard_points_table.csv        # Exact additive point lookup matrix
│   ├── model_performance_metrics.json    # AUC, KS, Gini, Brier scores
│   ├── cutoff_profit_optimization.csv    # Threshold financial simulations
│   └── sample_adverse_action_notice.json # Sample regulatory rejection notice
├── app.py                                # Streamlit interactive credit engine
├── run_pipeline.py                       # Single-command orchestrator
├── requirements.txt                      # Pinned Python dependencies
└── README.md                             # Project documentation
```

---

## Limitations
- Profit figures assume a $10,000 loan, 12% yield and 45% loss given default for every account.
- The model uses age as a feature, so the reason codes can cite it. A real US lender would need a fair-lending review.
- No out-of-time validation: the data has no application dates.

## 📜 License
This project is licensed under the MIT License.
