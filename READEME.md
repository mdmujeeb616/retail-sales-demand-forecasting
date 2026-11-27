# Retail Sales and Demand Forecasting System
## AI & ML Skill Lab · Semester III · Phase 1 Report
**Institution:** BMS College of Engineering, Bengaluru  
**Course Scope:** Problem Framing, Data Engineering, & AI Workflow  
**Evaluation Track:** HCL GUVI Skill Lab  

---

## 👥 Team Information
* **Team Name:** Tensor Squad  
* **Team Number:** []  
* **Members:**
  * [Md mujeeb] 
  * [bhavani G]
  * [Chiranjeev R] 
  * [Gnanendra V]

---

## 📂 Repository Structure
```at&t
retail-sales-demand-forecasting/
├── data/
│   └── retail_sales_dataset.csv     # Raw transaction ledger dataset
├── notebooks/
│   └── sales_forecasting_eda.ipynb  # Aggregation, feature engineering & baseline code
├── reports/
│   ├── progress_report.docx         # Comprehensive Phase 1 Word document
│   └── assessment_presentation.pptx # Model-ready presentation deck
└── README.md                        # Project documentation & summary
```

---

## 01 · Problem Framing
* **Problem Statement:** Retail businesses face critical operational uncertainties regarding inventory management—overstocking leads to capital lockup and expiration wastage, while understocking leads to stockouts and lost revenue. Estimating product-specific transaction demand before shifts allows supply chain category leads to optimize shelf spaces, balance logistical buffers, and secure procurement targets.
* **End Users & Decisions:**
  * **Store Managers:** Optimize daily staffing, processing queues, and shelf allocations.
  * **Category Leads:** Decide optimal inventory reorder points and product replenishment volumes.
  * **Supply Chain Logisticians:** Strategize warehouse-to-store distribution runs and cross-docking priorities.
* **ML Task & Objective:**
  * **Target Variable ($y$):** Daily quantity demanded per product category (discrete unit counts).
  * **Task Type:** Supervised Time-Series Regression.
  * **Evaluation Metrics:** Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
  * **Operational Goal:** Surpass the standard historical mean baseline performance (`MAE < 1.96`).

---

## 02 · Data Engineering & Preprocessing
* **Data Ingestion:** Sourced from static ledger configurations containing transactional columns (`Transaction ID`, `Date`, `Customer ID`, `Gender`, `Age`, `Product Category`, `Quantity`, `Price per Unit`, `Total Amount`).
* **Quality Auditing:** Validated across 1,000 index blocks. Found zero missing data cells, zero index duplicates, and 100% calculation compliance ($Quantity \times Price = Total\ Amount$).
* **Time-Series Transformation & Gap Filling:**
  * Transformed individual transactional lines into a strict chronological daily matrix aggregated by `Date` and `Product Category`.
  * Generated a zero-filled temporal grid for non-transaction active days, systematically structuralizing data dimensions to exactly **1,098 category-day records**.
* **Leakage-Free Feature Matrix ($X$):**
  * **Calendar Matrix:** `Day`, `DayOfWeek`, `Month`, `IsWeekend`.
  * **Lag Regressors:** Historical operational steps (`Lag_1`, `Lag_7`, `Lag_30`).
  * **Rolling Windows:** Lookback shift moving averages (`Rolling_Mean_7`, `Rolling_Mean_14`, `Rolling_Mean_30`).
* **Data Splitting & NumPy Scaling:**
  * Filtered out initial calculation warm-up periods to preserve **1,008 high-integrity rows**.
  * Split data chronologically (not randomly) into **80% Training** ($t < \text{26-Oct-2023}$) and **20% Testing** ($t \ge \text{26-Oct-2023}$).
  * Scaled feature matrices using NumPy row-broadcasting based strictly on training parameters to ensure no data leakage:
    $$X_{\text{scaled}} = \frac{X - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

---

## 03 · Data Understanding & Baseline Maths
* **Descriptive Statistics:**
  * **Dataset Target Bounds:** Minimum demand = 0.0 units, Maximum demand = 16.0 units.
  * **Central Tendencies:** Mean daily demand = 2.31 units, Median = 2.00 units, Standard Deviation = 2.70 units.
  * **Zero-Demand Probability:** $P(\text{demand} = 0) = 40.1\%$ (Highlights discrete sparse properties of store transactions).
* **NumPy Least-Squares Line Optimization:**
  Calculated a mathematical trend line utilizing the 7-day moving average column to map base trajectories without machine learning overhead:
  $$A = [\mathbf{1}, \mathbf{x}_{\text{RollingMean7}}]$$
  $$w = (A^T A)^{-1} A^T y \implies \text{Intercept: } 2.275, \text{ Slope: } 0.021$$
* **Evaluation Benchmarks:**
  * **Baseline 1 (Naive Yesterday Prediction / `Lag_1`):** `MAE = 2.63` | `RMSE = 3.48`
  * **Baseline 2 (Historical Training Target Mean):** `MAE = 1.96` | `RMSE = 2.38`
  * **NumPy Least-Squares Trend Model:** `MAE = 1.964`

---

## 04 · AI / ML Workflow & Lifecyle
Our system architecture scales systematically over the four-semester skill lab structure:
1. **Semester III (Current Phase):** Problem Framing, Time-Series Feature Engineering, Data Validation, and Structural Baseline Engineering.
2. **Semester IV (Upcoming Phase):** Implementing ML Regression algorithms (Ridge Regression, Random Forest Regressors, and Extreme Gradient Boosting - XGBoost) optimized to beat the `1.96 MAE` benchmark.
3. **Semester V:** Exploring Advanced Deep Learning Frameworks (LSTM Recurrent Neural Networks and Temporal Convolutional Networks).
4. **Semester VI:** Deployment onto production architectures (Azure Cloud Ecosystem with a structured stream analytics frontend UI).

---

## 🚀 Setup & Execution Instructions
To replicate the environment and explore the data engineering pipeline locally:

1. **Clone this repository:**
   ```bash
   git clone https://github.com<your-username>/retail-sales-demand-forecasting.git
   cd retail-sales-demand-forecasting
   ```
2. **Install required analytics packages:**
   ```bash
   pip install pandas numpy matplotlib seaborn
   ```
3. **Run the Notebook:**
   Launch Jupyter Notebook or VS Code, open `notebooks/sales_forecasting_eda.ipynb`, and execute all blocks chronologically to view data matrices, standardization outputs, and generated distribution plots.
