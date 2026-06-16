# ORION — Optimized Ride Intelligence & Operations Network

> **AAI-510 | Team 1 | University of San Diego**  
> Multi-model machine learning analysis of NCR ride-booking data covering demand forecasting, cancellation prediction, customer segmentation, and time-series analysis.

**Team Members:** 
1. Riyaz Khorasi
2. Prashant Khare
3. Nishchal P

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Notebook Walkthrough](#notebook-walkthrough)
- [Results Summary](#results-summary)
- [Key Business Insights](#key-business-insights)
- [Responsible AI](#responsible-ai)
- [Deployment Recommendations](#deployment-recommendations)
- [Tech Stack](#tech-stack)

---

## Project Overview

ORION applies a full end-to-end ML pipeline to 150,000 NCR (National Capital Region) ride-booking records to answer four operational questions:

| Question | ML Task | Best Model |
|---|---|---|
| How many rides will be booked in a given hour? | Regression | **GradientBoosting** (R² = 0.8646) |
| Will a booking be cancelled? | Classification | **XGBoost** (ROC-AUC = 0.9986) |
| What type of customer is this? | Clustering | **K-Means (K=10)** (Silhouette = 0.3113) |
| What will daily ride volume look like? | Time Series | **ARIMA(5,1,2)** (RMSE = 21.13) |

---

## Dataset

| Property | Value |
|---|---|
| Source | NCR Ride Bookings |
| Records | 150,000 |
| Raw Features | 21 |
| Engineered Features | 14 new → **35 total** |
| Date Range | 2024-01-01 to 2024-12-30 |
| Unique Customers | 101,450 |

**Raw features include:** Booking ID, Date/Time, Booking Status, Customer ID, Vehicle Type, Pickup/Drop Location, Avg VTAT, Avg CTAT, Ride Distance, Booking Value, Driver/Customer Ratings, Payment Method.

**Engineered features include:** Hour, DayOfWeek, Month, WeekOfYear, IsWeekend, TimePeriod, IsCancelled, CancelledByDriver, CancelledByCustomer, IsCompleted, RevenuePerKm.

**Missing value highlights:**

| Column | Missing % |
|---|---|
| Cancelled Rides by Customer | 93% |
| Incomplete Rides | 94% |
| Cancelled Rides by Driver | 82% |
| Driver / Customer Ratings | 38% |
| Booking Value / Ride Distance | 32% |
| Avg CTAT | 32% |

---

## Repository Structure

```
ORION/
├── ORION_ML_Notebook_Updated.ipynb   # Main analysis notebook (18 sections)
├── ncr_ride_bookings.csv             # Dataset (place in root before running)
├── README.md
```

---

## Installation

**Python 3.8+ required.**

```bash
# Clone the repo
git clone https://github.com/<your-org>/orion.git
cd orion

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn \
            xgboost lightgbm optuna statsmodels plotly shap
```

Place `ncr_ride_bookings.csv` in the project root, then open and run the notebook top-to-bottom:

```bash
jupyter notebook ORION_ML_Notebook_Updated.ipynb
```

> All 30 output figures are saved automatically to the working directory.

---

## Notebook Walkthrough

The notebook is structured across 18 sections:

| # | Section | Key Output |
|---|---|---|
| 1 | Setup & Imports | All libraries loaded |
| 2 | Data Loading & Preprocessing | 35-column dataframe, missing values imputed |
| 3 | Comprehensive EDA | Univariate / bivariate / correlation analysis |
| 4 | Time-Series Decomposition | Peak demand at **18:00**; monthly & hourly trends |
| 5 | Geospatial Demand Analysis | Top 15 pickup/drop hotspots; OD matrix |
| 6 | Customer Segmentation – K-Means & DBSCAN | K=9 (initial), 4 personas, DBSCAN 4 clusters |
| 7 | Ride Demand Forecasting – Regression | RF / XGBoost / LightGBM comparison |
| 7.5 | Advanced Regression Pipeline | 8-model Optuna pipeline; **GradientBoosting wins** |
| 8 | Cancellation Prediction – Classification | XGBoost AUC = 0.9986 |
| 8.5 | Advanced Classification Pipeline | 5-model pipeline; LR & SVM collapse noted |
| 9 | Time Series Forecasting | ARIMA(5,1,2) vs ES vs MA; near-random-walk finding |
| 10 | Advanced Clustering Pipeline | K-Means / DBSCAN / GMM / Hierarchical; K=10 wins |
| 11 | Model Evaluation Framework | Confusion matrix, ROC, regression bar charts |
| 12 | Fare Optimization & Surge Analysis | Surge stats; Rs. 51.85M total revenue |
| 13 | Bias & Fairness Audit | Vehicle-type & zone-level equity analysis |
| 14 | Responsible AI Considerations | Privacy, fairness findings, mitigations |
| 15 | Summary & Key Findings | Full results table across all 4 tasks |
| 16–17 | Business Dashboards | 9-panel EDA + 6-panel model performance |
| 18 | Executive Summary & Deployment | Deployment strategy, monitoring, risk mitigation |

---

## Results Summary

### Regression — Hourly Ride Demand Forecasting

Target: ride count per hour, aggregated to 8,717 hourly rows (Train: 6,973 · Test: 1,744).

**Section 7 — Quick comparison:**

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Random Forest | 4.096 | 3.014 | 0.8370 |
| XGBoost (Optuna) | 3.829 | 2.865 | 0.8576 |
| **LightGBM (Optuna)** | **3.780** | **2.839** | **0.8612** |

**Section 7.5 — Full 8-model Optuna pipeline:**

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **GradientBoosting** | **3.733** | **2.792** | **0.8646** |
| LightGBM | 3.780 | 2.839 | 0.8612 |
| XGBoost | 3.829 | 2.865 | 0.8576 |
| Random Forest | 4.096 | 3.014 | 0.8370 |
| SVR | 5.426 | 4.142 | 0.7140 |
| Lasso | 8.093 | 6.401 | 0.3638 |
| Ridge | 8.097 | 6.406 | 0.3631 |
| LinearRegression | 8.098 | 6.388 | 0.3630 |

> Linear models underfit significantly (R² ≈ 0.36), confirming non-linear demand patterns.

---

### Classification — Cancellation Prediction

Target: binary `IsCancelled`. Train: 120,000 · Test: 30,000 · Base cancel rate: 25.0%.

**Section 8.5 — 5-model pipeline:**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost** | **99.56%** | **99.28%** | **98.96%** | **0.9912** | **0.9986** |
| RandomForest | 99.55% | 99.25% | 98.96% | 0.9911 | 0.9984 |
| GradientBoosting | 99.34% | 98.41% | 98.96% | 0.9868 | 0.9974 |
| LogisticRegression | 75.00% | 0.00% | 0.00% | 0.0000 | 0.5352 |
| SVM (LinearSVC) | 75.00% | 0.00% | 0.00% | 0.0000 | 0.5351 |

> ⚠️ LogisticRegression and SVM collapsed to the majority class. Tree-based models are strongly preferred for this dataset.

---

### Time Series — Daily Ride Volume Forecasting

Train: 292 days · Test: 73 days.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **ARIMA(5,1,2)** | **21.13** | **17.06** | **−0.014** |
| ARIMA(3,1,1) | 21.20 | 17.09 | −0.021 |
| Exponential Smoothing (α=0.2) | 21.48 | 17.52 | −0.047 |
| Moving Average (window=7) | 23.29 | 18.95 | −0.232 |

> ⚠️ All models return negative R² on the test set. Daily ride volume behaves as near-stationary noise at this aggregation level — hourly-level regression (Section 7) is far more predictive.

---

### Customer Clustering — Segmentation

101,450 customer profiles · 7 behavioural features (TotalRides, TotalSpend, AvgSpend, AvgDistance, AvgRating, WeekendPct, CancelRate).

**Section 10 — 4-algorithm comparison (K-Means K sweep K=2–10):**

| Algorithm | Clusters | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---|---|---|---|
| **K-Means** | **10** | **0.3113** | **0.924** | **38,691** |
| DBSCAN | 8 | 0.3088 | 1.340 | 10,328 |
| Gaussian Mixture | 10 | 0.2716 | 0.963 | 27,420 |
| Hierarchical (Ward) | 10 | 0.2620 | 0.975 | 33,033 |

**Rider personas (K=10):**

| Persona | Count | Share |
|---|---|---|
| Occasional Riders | 72,192 | 71.2% |
| Weekend Commuters | 28,298 | 27.9% |
| High-Value Loyalists | 547 | 0.5% |
| Frequent Cancellers | 413 | 0.4% |

---

## Key Business Insights

**Revenue**
- Total revenue: **Rs. 51,846,183** across 102,000 completed rides
- Average booking value: **Rs. 508.30** · Median: Rs. 414.00 · Revenue per km: Rs. 37.88

**Demand Patterns**
- Peak ride demand hour: **18:00** (evening commute)
- Peak surge hour: **00:00** (midnight) at **1.81×** — a separate supply-scarcity effect distinct from demand peak
- Surge multiplier range: 1.00× – 4.00× · Mean: 1.77× · Median: 1.09×

**Top Pickup Zones**
1. Khandsa — 949 rides
2. Barakhamba Road — 946 rides
3. Saket — 931 rides

**Cancellations**
- Overall cancellation rate: **25.0%** — uniform across all vehicle types (24.5–25.3%)
- Driver cancellations (~17–19%) significantly exceed customer cancellations (~7%) across all types
- Highest-risk zone cancellation rate: **0.270** vs lowest **0.214** (1.26× disparity)

---

## Responsible AI

### Data Privacy
- Customer IDs are opaque tokens — no PII (name, phone, email) present
- Locations use zone labels, not GPS coordinates
- Production systems should add differential privacy on aggregates and strict access controls on raw logs

### Fairness Findings
1. **Vehicle-type parity** — Driver cancellation rates are broadly similar across types (~17–19%). Bike (18.1%) and Go Sedan (18.5%) are marginally above the average — worth monitoring but not a clear outlier.
2. **Geographic inequality** — Zone-level cancellation disparity is 1.26× (0.270 vs 0.214). Surge pricing may amplify existing fare gaps between premium and non-premium zones.
3. **Proxy risk** — The classifier uses pickup zone and vehicle type, which may correlate with socioeconomic factors and encode historical bias.

### Mitigations
- Apply equalized-odds post-processing to the cancellation classifier
- Monitor disparate impact ratio across vehicle types and zones quarterly
- Use SHAP values (already implemented in Section 14) for individual prediction audits
- Publish Model Cards documenting intended use, limitations, and fairness metrics
- Implement rider/driver feedback loops to flag misclassified cancellations

---

## Deployment Recommendations

### Immediate (Week 1–2)
1. **Deploy GradientBoosting** for hourly demand forecasting (R² = 0.8646) — use predictions to schedule driver shifts
2. **Deploy XGBoost** for cancellation risk scoring (AUC = 0.9986, false-negative rate = 1.0%) — trigger proactive driver incentives on high-risk bookings
3. Set real-time surge pricing with a **4.00× hard cap**
4. Prioritise driver supply in **Vinobapuri** (highest-cancel zone)

### Ongoing Monitoring (Weekly)
- Track model performance vs actual data; alert on >5% degradation
- Refresh time-series model as new daily data accrues
- Monitor customer cluster drift and persona distribution shifts
- Review cancellation patterns by vehicle type and zone

### Advanced Initiatives (Month 2+)
- Ensemble the top 3 regression models (GradientBoosting + LightGBM + XGBoost)
- Build personalised pricing strategy per rider persona
- Design causal model for cancellation root causes
- Deploy A/B testing framework for surge pricing experiments
- Set up CI/CD pipeline for automated model retraining

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn`, `plotly` |
| Machine learning | `scikit-learn` (pipelines, GridSearchCV, RandomizedSearchCV) |
| Gradient boosting | `xgboost`, `lightgbm` |
| Hyperparameter tuning | `optuna` (TPE sampler) |
| Time series | `statsmodels` (ARIMA) |
| Explainability | `shap` (TreeExplainer) |
| Dimensionality reduction | `PCA` (sklearn) |

---

## Citation

If you use this work, please cite:

```
Khorasi, R., Khare, P., & P, N. (2024). ORION – Optimized Ride Intelligence & Operations Network.
AAI-510, Team 1, University of San Diego.
```

---

