# Zaria Fashion — Data-Driven Analytics Dashboard

A complete analytics platform for **Zaria Fashion**, a pan-India ethnic wear brand.
Built with Streamlit — no external database, no pickle files, no login required.

---

## 📦 Files in this repository

| File | Purpose |
|---|---|
| `app.py` | Complete single-file Streamlit application |
| `requirements.txt` | Python dependencies |
| `zaria_25col_survey.csv` | Survey dataset (1,200 respondents · 25 columns) |
| `README.md` | This file |

---

## 🚀 Deploy on Streamlit Cloud (recommended)

1. Fork or upload all files to a **GitHub repository** (keep them flat — no sub-folders)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Connect your GitHub repo
5. Set **Main file path** → `app.py`
6. Click **Deploy** — done in ~2 minutes

---

## 💻 Run locally

```bash
# 1. Clone / download the repo
git clone https://github.com/YOUR_USERNAME/zaria-dashboard.git
cd zaria-dashboard

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

---

## 📊 Dashboard Pages

| Page | Analysis type | Algorithms / Charts |
|---|---|---|
| 🏠 Overview | Descriptive | KPI cards, interest distribution, region heatmap |
| 📊 Descriptive | Descriptive | Demographics, psychographics, product ownership, behaviour |
| 🔍 Diagnostic | Diagnostic | Correlation heatmap, cross-tab explorer, funnel analysis |
| 👥 Clustering | Predictive | K-Means, elbow curve, silhouette score, PCA scatter |
| 🔗 Association Rules | Predictive | Apriori — support, confidence, lift, network graph |
| 🎯 Classification | Predictive | Random Forest · XGBoost · Logistic Regression · Accuracy · Precision · Recall · F1 · ROC-AUC · Feature Importance |
| 💰 Regression & CLV | Predictive | Linear · Ridge · Random Forest Regressor · R² · RMSE · CLV tiering |
| 🆕 New Customer Predictor | Prescriptive | Upload CSV → predict interest · cluster · spend · offer · channel |

---

## 🧠 Target Variable Engineering

Since the 25-column survey dataset has no pre-labelled "will you buy" column, the app
engineers the classification target from the 5 strongest signal columns:

| Column | Weight |
|---|---|
| `brand_openness` | 35% |
| `online_purchase_confidence` | 25% |
| `purchase_frequency` | 20% |
| `price_sensitivity` | 10% |
| `fashion_identity` | 10% |

Score thresholds → **Interested** / **Neutral** / **Not_Interested**

---

## 📁 Dataset — 25 Survey Columns

| # | Column | Type | Used for |
|---|---|---|---|
| 1 | age_group | Categorical | Demographics, Clustering, Regression |
| 2 | region | Categorical | Demographics, ARM, Clustering |
| 3 | city_tier | Categorical | Demographics, Clustering, Regression |
| 4 | occupation | Categorical | Demographics, Clustering |
| 5 | fashion_identity | Categorical | **Psychographic**, Clustering, Classification |
| 6 | price_sensitivity | Categorical | **Psychographic**, Regression, Classification |
| 7 | brand_openness | Categorical | **Psychographic**, Classification ★ top feature |
| 8 | online_purchase_confidence | Categorical | **Psychographic**, Classification, Clustering |
| 9 | sustainability_consciousness | Categorical | **Psychographic**, Clustering |
| 10 | purchase_frequency | Categorical | Behavioural, Regression |
| 11 | preferred_shopping_channel | Categorical | Behavioural, Clustering |
| 12 | discovery_channel | Categorical | Purchase trigger, Clustering |
| 13 | conversion_trigger | Categorical | Purchase trigger, Classification |
| 14 | discount_preference | Categorical | Purchase trigger, Clustering |
| 15–22 | owns_kurti … owns_lehenga | Binary (0/1) | **ARM basket** |
| 23 | fabric_preference | Categorical | ARM, Clustering |
| 24 | color_preference | Categorical | ARM |
| 25 | monthly_income_band | Categorical | Regression (primary IV) |

---

## ⚙️ No Pickle Files

All models are trained **in-session** using `@st.cache_resource` — no pickle files needed.
Models persist for the duration of the browser session and retrain automatically on first load.
The New Customer Predictor uses the same in-session trained models directly.

---

## 🛠️ Tech Stack

- **App framework:** Streamlit
- **Data:** Pandas · NumPy
- **ML:** Scikit-learn · XGBoost · imbalanced-learn (SMOTE)
- **ARM:** MLxtend (Apriori + association_rules)
- **Visualisation:** Plotly · Seaborn · Matplotlib · NetworkX

---

*Built for Zaria Fashion — Pan-India ethnic wear brand · Survey data · 1,200 respondents*
