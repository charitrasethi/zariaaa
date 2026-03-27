"""
Zaria Fashion — Data-Driven Analytics Dashboard
Single-file Streamlit app · No pickle files · Models trained in-session
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder, StandardScaler, label_binarize,
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from mlxtend.frequent_patterns import apriori, association_rules

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Zaria Fashion Analytics",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stSidebar"]{background:#f4f6f8}
.kcard{background:#fff;border:1px solid #dee2e6;border-radius:10px;
       padding:18px 12px;text-align:center;height:90px}
.kval{font-size:28px;font-weight:700;margin:0}
.klbl{font-size:11px;color:#6c757d;margin-top:4px}
.sec{font-size:15px;font-weight:600;border-left:4px solid #1D9E75;
     padding-left:10px;margin:22px 0 10px}
.ibox{background:#e8f5f0;border-left:4px solid #1D9E75;
      padding:10px 14px;border-radius:6px;font-size:13px;margin:6px 0}
.wbox{background:#fff8e1;border-left:4px solid #ffc107;
      padding:10px 14px;border-radius:6px;font-size:13px;margin:6px 0}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
DATA_FILE = "zaria_25col_survey.csv"

BINARY_COLS = [
    "owns_kurti","owns_salwar_suit","owns_palazzo","owns_indo_western",
    "owns_night_suit","owns_bedding_set","owns_saree","owns_lehenga",
]

ORDINAL_MAPS = {
    "age_group":{"Under_18":0,"18-24":1,"25-34":2,"35-44":3,"45-54":4,"55+":5},
    "monthly_income_band":{"Below_20K":1,"20K_40K":2,"40K_70K":3,"70K_120K":4,"Above_120K":5},
    "purchase_frequency":{"Rarely":1,"Festival_Only":2,"Every_6_Months":3,"Every_2_3_Months":4,"Monthly_Plus":5},
    "online_purchase_confidence":{"Not_Confident_At_All":1,"Not_Very_Confident":2,"Neutral":3,"Fairly_Confident":4,"Very_Confident":5},
    "price_sensitivity":{"Extremely_Price_Sensitive":1,"Price_Conscious":2,"Balanced":3,"Quality_Over_Price":4,"Price_Irrelevant":5},
    "brand_openness":{"Very_Loyal_One_Brand":1,"Loyal_But_Open":2,"Multi_Brand_Shopper":3,"No_Brand_Preference":4},
    "sustainability_consciousness":{"Not_Important":1,"Neutral":2,"Somewhat_Conscious":3,"Very_Conscious":4},
}

CAT_COLS = [
    "region","city_tier","occupation","fashion_identity",
    "preferred_shopping_channel","discovery_channel",
    "conversion_trigger","discount_preference","fabric_preference","color_preference",
]

INC_MID  = {"Below_20K":12000,"20K_40K":30000,"40K_70K":55000,"70K_120K":95000,"Above_120K":160000}
FREQ_MUL = {"Monthly_Plus":12,"Every_2_3_Months":5,"Every_6_Months":2,"Festival_Only":2,"Rarely":1}
PS_FAC   = {"Extremely_Price_Sensitive":0.55,"Price_Conscious":0.80,"Balanced":1.0,"Quality_Over_Price":1.30,"Price_Irrelevant":1.75}

CLUSTER_NAMES = {
    0:"Festival Splurger",1:"Urban Fusion Millennial",
    2:"Daily Cotton Homemaker",3:"Premium Occasion Shopper",
    4:"Budget-Conscious Student",5:"The Gifter",
}
CLUSTER_OFFERS = {
    "Festival Splurger":        ("Festival Sale 28% off salwar suits","WhatsApp + Local retail"),
    "Urban Fusion Millennial":  ("Buy-2-Get-1 Indo-western + Palazzo bundle","Instagram Reels + D2C"),
    "Daily Cotton Homemaker":   ("Free shipping on cotton kurtis > ₹799","WhatsApp + Word of mouth"),
    "Premium Occasion Shopper": ("Personalised offer + early collection access","Email + Brand website"),
    "Budget-Conscious Student": ("First order ₹150 off + COD available","Instagram + Social commerce"),
    "The Gifter":               ("Gift bundle: kurti + bedding + gift wrap","WhatsApp + Marketplace"),
}
C_COLORS = ["#1D9E75","#378ADD","#BA7517","#534AB7","#E24B4A","#888780"]

EXPECTED_COLS = [
    "age_group","region","city_tier","occupation",
    "fashion_identity","price_sensitivity","brand_openness",
    "online_purchase_confidence","sustainability_consciousness",
    "purchase_frequency","preferred_shopping_channel","discovery_channel",
    "conversion_trigger","discount_preference",
    "owns_kurti","owns_salwar_suit","owns_palazzo","owns_indo_western",
    "owns_night_suit","owns_bedding_set","owns_saree","owns_lehenga",
    "fabric_preference","color_preference","monthly_income_band",
]

# ─────────────────────────────────────────────────────────────────────────────
# DATA UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def _engineer_target(df: pd.DataFrame) -> pd.DataFrame:
    bo = df["brand_openness"].map(ORDINAL_MAPS["brand_openness"]).fillna(2)
    oc = df["online_purchase_confidence"].map(ORDINAL_MAPS["online_purchase_confidence"]).fillna(3)
    pf = df["purchase_frequency"].map(ORDINAL_MAPS["purchase_frequency"]).fillna(2)
    ps = df["price_sensitivity"].map(ORDINAL_MAPS["price_sensitivity"]).fillna(3)
    fi = df["fashion_identity"].map({"Deeply_Traditional":1,"Culturally_Rooted":2,"Comfort_First":2,
                                      "Occasion_Driven":3,"Fusion_Lover":4,"Trend_First":4}).fillna(2)
    score = bo*0.35 + oc*0.25 + pf*0.20 + ps*0.10 + fi*0.10
    df = df.copy()
    df["zaria_interest_label"] = pd.cut(score, bins=[0,1.9,2.7,10],
                                         labels=["Not_Interested","Neutral","Interested"])
    return df

def _engineer_spend(df: pd.DataFrame) -> pd.DataFrame:
    inc   = df["monthly_income_band"].map(INC_MID).fillna(30000)
    fm    = df["purchase_frequency"].map(FREQ_MUL).fillna(2)
    ps    = df["price_sensitivity"].map(PS_FAC).fillna(1.0)
    np.random.seed(42)
    noise = np.random.normal(0, 2500, len(df))
    df = df.copy()
    df["estimated_annual_spend"] = np.clip(inc*0.10*fm*ps + noise, 500, 250000).round(-1)
    return df

def _encode(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for col, m in ORDINAL_MAPS.items():
        if col in d.columns:
            d[col+"_enc"] = d[col].map(m).fillna(float(np.median(list(m.values()))))
    for col in CAT_COLS:
        if col in d.columns:
            d[col+"_enc"] = pd.Categorical(d[col]).codes.astype(float)
    for col in BINARY_COLS:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0).astype(int)
    return d

def _feature_matrix(df: pd.DataFrame):
    enc  = _encode(df)
    cols = ([c+"_enc" for c in ORDINAL_MAPS if c+"_enc" in enc.columns] +
            [c+"_enc" for c in CAT_COLS    if c+"_enc" in enc.columns] +
            [c        for c in BINARY_COLS if c         in enc.columns])
    return enc[cols].fillna(0), cols

@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df = _engineer_target(df)
    df = _engineer_spend(df)
    return df

def validate_upload(df: pd.DataFrame):
    errors, warns = [], []
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {missing}")
    for col in BINARY_COLS:
        if col in df.columns:
            if not df[col].astype(str).str.strip().isin(["0","1","0.0","1.0"]).all():
                errors.append(f"'{col}' must contain only 0 or 1.")
    if len(df) < 5:
        errors.append("Need at least 5 rows.")
    for col, pct in (df.isnull().mean()*100).items():
        if pct > 50:
            warns.append(f"'{col}' is {pct:.0f}% missing — predictions may be less accurate.")
    return errors, warns

# ─────────────────────────────────────────────────────────────────────────────
# CACHED MODELS  (no pickle — lives in session memory)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def _train_classifiers():
    df = load_data()
    X, feat_cols = _feature_matrix(df)
    le = LabelEncoder()
    y  = le.fit_transform(df["zaria_interest_label"].astype(str))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    X_tr_sm, y_tr_sm = SMOTE(random_state=42).fit_resample(X_tr, y_tr)

    models = {
        "Random Forest":      RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
        "XGBoost":            XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1,
                                            random_state=42, eval_metric="mlogloss", verbosity=0),
        "Logistic Regression":LogisticRegression(max_iter=1000, random_state=42),
    }
    results, trained = {}, {}
    for name, mdl in models.items():
        mdl.fit(X_tr_sm, y_tr_sm)
        yp   = mdl.predict(X_te)
        yprb = mdl.predict_proba(X_te)
        results[name] = dict(
            accuracy  = accuracy_score(y_te, yp),
            precision = precision_score(y_te, yp, average="weighted", zero_division=0),
            recall    = recall_score(y_te, yp, average="weighted", zero_division=0),
            f1        = f1_score(y_te, yp, average="weighted", zero_division=0),
            y_pred=yp, y_prob=yprb, cm=confusion_matrix(y_te, yp),
        )
        trained[name] = mdl
    return trained, results, X_te, y_te, le, feat_cols

@st.cache_resource
def _train_regressors():
    df = load_data()
    X, feat_cols = _feature_matrix(df)
    y = np.log1p(df["estimated_annual_spend"].values)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr);  X_te_sc = sc.transform(X_te)

    specs = {
        "Linear Regression": (LinearRegression(),                                    True),
        "Ridge Regression":  (Ridge(alpha=1.0),                                      True),
        "Random Forest Reg": (RandomForestRegressor(n_estimators=200, max_depth=8,
                                                     random_state=42, n_jobs=-1),    False),
    }
    results, trained = {}, {}
    for name,(mdl,use_sc) in specs.items():
        Xtr_ = X_tr_sc if use_sc else X_tr;  Xte_ = X_te_sc if use_sc else X_te
        mdl.fit(Xtr_, y_tr)
        yp   = mdl.predict(Xte_)
        yp_r = np.expm1(yp);  yt_r = np.expm1(y_te)
        results[name] = dict(
            rmse=float(np.sqrt(mean_squared_error(yt_r, yp_r))),
            mae =float(mean_absolute_error(yt_r, yp_r)),
            r2  =float(r2_score(y_te, yp)),
            y_pred=yp_r, y_actual=yt_r,
        )
        trained[name] = (mdl, sc if use_sc else None)
    return trained, results, feat_cols, sc

@st.cache_resource
def _train_cluster(n_clusters=6):
    df  = load_data()
    enc = _encode(df)
    cf  = ["fashion_identity_enc","price_sensitivity_enc","brand_openness_enc",
           "online_purchase_confidence_enc","sustainability_consciousness_enc",
           "purchase_frequency_enc"] + BINARY_COLS
    cf  = [c for c in cf if c in enc.columns]
    X   = enc[cf].fillna(0).values
    sc  = StandardScaler();  Xs = sc.fit_transform(X)
    km  = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(Xs)
    return km, sc, cf

@st.cache_data
def _elbow_data():
    df  = load_data()
    enc = _encode(df)
    cf  = ["fashion_identity_enc","price_sensitivity_enc","brand_openness_enc",
           "online_purchase_confidence_enc","sustainability_consciousness_enc",
           "purchase_frequency_enc"] + BINARY_COLS
    cf  = [c for c in cf if c in enc.columns]
    X   = enc[cf].fillna(0).values
    Xs  = StandardScaler().fit_transform(X)
    ine,sil = [],[]
    for k in range(2,10):
        km  = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(Xs)
        ine.append(km.inertia_)
        sil.append(silhouette_score(Xs, lbl))
    return ine, sil

@st.cache_data
def _run_arm(min_sup, min_conf, region):
    df = load_data()
    if region != "All":
        df = df[df["region"]==region]
    if len(df) < 20:
        return pd.DataFrame(), 0
    basket = df[BINARY_COLS].copy()
    for fab in df["fabric_preference"].dropna().unique():
        basket[f"Fabric {fab.replace('_',' ')}"] = (df["fabric_preference"]==fab).astype(int)
    for col in df["color_preference"].dropna().unique():
        basket[f"Color {col.replace('_',' ')}"]  = (df["color_preference"]==col).astype(int)
    basket.columns = [c.replace("owns_","").replace("_"," ").title() for c in basket.columns]
    basket = basket.astype(bool)
    freq   = apriori(basket, min_support=min_sup, use_colnames=True)
    if freq.empty:
        return pd.DataFrame(), len(df)
    rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
    rules = rules[rules["lift"]>=1.0].copy()
    rules.sort_values("lift", ascending=False, inplace=True)
    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: " + ".join(sorted(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: " + ".join(sorted(x)))
    return rules[["antecedents_str","consequents_str","support","confidence","lift"]].round(4), len(df)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
PAGES = [
    "🏠  Overview",
    "📊  Descriptive",
    "🔍  Diagnostic",
    "👥  Clustering",
    "🔗  Association Rules",
    "🎯  Classification",
    "💰  Regression & CLV",
    "🆕  New Customer Predictor",
]
st.sidebar.markdown("## 👗 Zaria Fashion")
st.sidebar.markdown("*Analytics Intelligence Platform*")
st.sidebar.markdown("---")
page = st.sidebar.radio("", PAGES, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("1,200 respondents · 25 survey columns · Pan-India")
st.sidebar.caption("K-Means · Apriori · RF · XGBoost · Ridge")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == PAGES[0]:
    st.title("🏠 Executive Overview")
    st.caption("Founder's 60-second market snapshot")
    df = load_data()

    interested = (df["zaria_interest_label"]=="Interested").sum()
    neutral    = (df["zaria_interest_label"]=="Neutral").sum()
    not_int    = (df["zaria_interest_label"]=="Not_Interested").sum()
    avg_spend  = df["estimated_annual_spend"].mean()

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    for col,(val,lbl,clr) in zip([c1,c2,c3,c4,c5,c6],[
        (len(df),         "Total Respondents",  "#2C2C2A"),
        (f"{interested:,}","Interested",         "#1D9E75"),
        (f"{neutral:,}",   "Neutral",            "#FFC107"),
        (f"{not_int:,}",   "Not Interested",     "#E24B4A"),
        (f"₹{avg_spend/1000:.1f}K","Avg Annual Spend","#185FA5"),
        (f"{interested/len(df)*100:.0f}%","Interest Rate","#534AB7"),
    ]):
        with col:
            st.markdown(f"<div class='kcard'><div class='kval' style='color:{clr}'>{val}</div><div class='klbl'>{lbl}</div></div>",unsafe_allow_html=True)

    st.markdown("---")
    r1,r2,r3 = st.columns(3)
    with r1:
        st.markdown("<div class='sec'>Interest Distribution</div>",unsafe_allow_html=True)
        fig=px.pie(names=["Interested","Neutral","Not Interested"],values=[interested,neutral,not_int],
                   color_discrete_sequence=["#1D9E75","#FFC107","#E24B4A"],hole=0.45)
        fig.update_traces(textposition="outside",textinfo="percent+label")
        fig.update_layout(showlegend=False,height=270,margin=dict(t=5,b=5,l=5,r=5))
        st.plotly_chart(fig,use_container_width=True)
    with r2:
        st.markdown("<div class='sec'>Interested by Region</div>",unsafe_allow_html=True)
        rdf=df[df["zaria_interest_label"]=="Interested"]["region"].value_counts().reset_index()
        rdf.columns=["Region","Count"]; rdf["Region"]=rdf["Region"].str.replace("_"," ")
        fig2=px.bar(rdf,x="Count",y="Region",orientation="h",color="Count",
                    color_continuous_scale=["#9FE1CB","#085041"],text="Count")
        fig2.update_traces(textposition="outside")
        fig2.update_layout(height=270,coloraxis_showscale=False,margin=dict(t=5,b=5,l=5,r=5),yaxis_title="",xaxis_title="")
        st.plotly_chart(fig2,use_container_width=True)
    with r3:
        st.markdown("<div class='sec'>City Tier</div>",unsafe_allow_html=True)
        tdf=df["city_tier"].value_counts().reset_index(); tdf.columns=["Tier","Count"]
        fig3=px.bar(tdf,x="Tier",y="Count",color="Tier",
                    color_discrete_sequence=["#1D9E75","#378ADD","#BA7517","#888780"],text="Count")
        fig3.update_traces(textposition="outside")
        fig3.update_layout(height=270,showlegend=False,margin=dict(t=5,b=5,l=5,r=5),xaxis_title="",yaxis_title="")
        st.plotly_chart(fig3,use_container_width=True)

    r2a,r2b = st.columns(2)
    with r2a:
        st.markdown("<div class='sec'>Fashion Identity</div>",unsafe_allow_html=True)
        fidf=df["fashion_identity"].value_counts().reset_index(); fidf.columns=["Identity","Count"]
        fidf["Identity"]=fidf["Identity"].str.replace("_"," ")
        fig4=px.bar(fidf,x="Identity",y="Count",color="Count",
                    color_continuous_scale=["#CECBF6","#26215C"],text="Count")
        fig4.update_traces(textposition="outside")
        fig4.update_layout(height=290,coloraxis_showscale=False,margin=dict(t=5,b=5,l=5,r=5),xaxis_title="",xaxis_tickangle=-15)
        st.plotly_chart(fig4,use_container_width=True)
    with r2b:
        st.markdown("<div class='sec'>Top Conversion Triggers</div>",unsafe_allow_html=True)
        ctdf=df["conversion_trigger"].value_counts().reset_index(); ctdf.columns=["Trigger","Count"]
        ctdf["Trigger"]=ctdf["Trigger"].str.replace("_"," ")
        fig5=px.bar(ctdf,x="Count",y="Trigger",orientation="h",color="Count",
                    color_continuous_scale=["#B5D4F4","#042C53"],text="Count")
        fig5.update_traces(textposition="outside")
        fig5.update_layout(height=290,coloraxis_showscale=False,margin=dict(t=5,b=5,l=5,r=5),yaxis_title="",xaxis_title="")
        st.plotly_chart(fig5,use_container_width=True)

    st.markdown("---")
    top_trigger=df["conversion_trigger"].value_counts().idxmax().replace("_"," ")
    top_channel=df["preferred_shopping_channel"].value_counts().idxmax().replace("_"," ")
    top_inc=df["monthly_income_band"].value_counts().idxmax().replace("_"," ")
    i1,i2,i3,i4=st.columns(4)
    with i1: st.markdown(f"<div class='ibox'>🎯 <b>{interested/len(df)*100:.0f}%</b> interested — strong product-market fit signal.</div>",unsafe_allow_html=True)
    with i2: st.markdown(f"<div class='ibox'>🔑 Top trigger: <b>{top_trigger}</b> — lead with this in launch messaging.</div>",unsafe_allow_html=True)
    with i3: st.markdown(f"<div class='ibox'>🛒 Preferred channel: <b>{top_channel}</b> — invest here first.</div>",unsafe_allow_html=True)
    with i4: st.markdown(f"<div class='ibox'>💰 Dominant income: <b>{top_inc}</b> — price ₹800–₹2,500 for widest reach.</div>",unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — DESCRIPTIVE
# ─────────────────────────────────────────────────────────────────────────────
elif page == PAGES[1]:
    st.title("📊 Descriptive Analysis")
    df = load_data()
    with st.sidebar:
        st.markdown("### Filters")
        sr = st.multiselect("Region",    sorted(df["region"].unique()),   default=list(df["region"].unique()))
        st_ = st.multiselect("City Tier", sorted(df["city_tier"].unique()), default=list(df["city_tier"].unique()))
        sa = st.multiselect("Age Group", sorted(df["age_group"].unique()), default=list(df["age_group"].unique()))
    df = df[df["region"].isin(sr)&df["city_tier"].isin(st_)&df["age_group"].isin(sa)].copy()
    st.caption(f"Showing **{len(df):,}** respondents")

    st.markdown("<div class='sec'>Demographics</div>",unsafe_allow_html=True)
    d1,d2,d3=st.columns(3)
    with d1:
        age_o=["Under_18","18-24","25-34","35-44","45-54","55+"]
        adf=df["age_group"].value_counts().reindex(age_o,fill_value=0).reset_index(); adf.columns=["Age","Count"]
        fig=px.bar(adf,x="Age",y="Count",text="Count",color="Count",color_continuous_scale=["#9FE1CB","#085041"],title="Age")
        fig.update_traces(textposition="outside"); fig.update_layout(height=300,coloraxis_showscale=False,margin=dict(t=40,b=5,l=5,r=5),xaxis_title="")
        st.plotly_chart(fig,use_container_width=True)
    with d2:
        odf=df["occupation"].value_counts().reset_index(); odf.columns=["Occupation","Count"]
        odf["Occupation"]=odf["Occupation"].str.replace("_"," ")
        fig2=px.pie(odf,names="Occupation",values="Count",hole=0.38,title="Occupation",color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_layout(height=300,margin=dict(t=40,b=5,l=5,r=5))
        st.plotly_chart(fig2,use_container_width=True)
    with d3:
        inc_o=["Below_20K","20K_40K","40K_70K","70K_120K","Above_120K"]
        idf=df["monthly_income_band"].value_counts().reindex(inc_o,fill_value=0).reset_index(); idf.columns=["Income","Count"]
        fig3=px.bar(idf,x="Income",y="Count",text="Count",color="Count",color_continuous_scale=["#B5D4F4","#042C53"],title="Income")
        fig3.update_traces(textposition="outside"); fig3.update_layout(height=300,coloraxis_showscale=False,margin=dict(t=40,b=5,l=5,r=5),xaxis_title="",xaxis_tickangle=-15)
        st.plotly_chart(fig3,use_container_width=True)

    st.markdown("<div class='sec'>Psychographics</div>",unsafe_allow_html=True)
    p1,p2,p3=st.columns(3)
    with p1:
        ps_o=["Extremely_Price_Sensitive","Price_Conscious","Balanced","Quality_Over_Price","Price_Irrelevant"]
        pdf=df["price_sensitivity"].value_counts().reindex(ps_o,fill_value=0).reset_index(); pdf.columns=["Sensitivity","Count"]
        pdf["Sensitivity"]=pdf["Sensitivity"].str.replace("_"," ")
        fig4=px.bar(pdf,x="Count",y="Sensitivity",orientation="h",color="Count",color_continuous_scale=["#FAC775","#412402"],text="Count",title="Price Sensitivity")
        fig4.update_traces(textposition="outside"); fig4.update_layout(height=300,coloraxis_showscale=False,margin=dict(t=40,b=5,l=5,r=5),yaxis_title="")
        st.plotly_chart(fig4,use_container_width=True)
    with p2:
        bo_o=["Very_Loyal_One_Brand","Loyal_But_Open","Multi_Brand_Shopper","No_Brand_Preference"]
        bdf=df["brand_openness"].value_counts().reindex(bo_o,fill_value=0).reset_index(); bdf.columns=["Openness","Count"]
        bdf["Openness"]=bdf["Openness"].str.replace("_"," ")
        fig5=px.funnel(bdf,x="Count",y="Openness",color_discrete_sequence=["#1D9E75"],title="Brand Openness")
        fig5.update_layout(height=300,margin=dict(t=40,b=5,l=5,r=5))
        st.plotly_chart(fig5,use_container_width=True)
    with p3:
        sc_df=df["sustainability_consciousness"].value_counts().reset_index(); sc_df.columns=["Level","Count"]
        sc_df["Level"]=sc_df["Level"].str.replace("_"," ")
        fig6=px.pie(sc_df,names="Level",values="Count",hole=0.38,title="Sustainability",color_discrete_sequence=["#173404","#3B6D11","#97C459","#C0DD97"])
        fig6.update_layout(height=300,margin=dict(t=40,b=5,l=5,r=5))
        st.plotly_chart(fig6,use_container_width=True)

    st.markdown("<div class='sec'>Product Ownership by Region (%)</div>",unsafe_allow_html=True)
    heat=df.groupby("region")[BINARY_COLS].mean().round(3)*100
    heat.index=heat.index.str.replace("_"," ")
    heat.columns=[c.replace("owns_","").replace("_"," ").title() for c in heat.columns]
    fig7=px.imshow(heat,color_continuous_scale="Greens",text_auto=".0f",aspect="auto",labels=dict(color="%"))
    fig7.update_layout(height=330,margin=dict(t=20,b=5,l=10,r=10))
    st.plotly_chart(fig7,use_container_width=True)

    st.markdown("<div class='sec'>Fabric & Colour Preferences</div>",unsafe_allow_html=True)
    f1,f2=st.columns(2)
    with f1:
        fabdf=df["fabric_preference"].value_counts().reset_index(); fabdf.columns=["Fabric","Count"]
        fabdf["Fabric"]=fabdf["Fabric"].str.replace("_"," ")
        fig8=px.bar(fabdf,x="Fabric",y="Count",text="Count",color="Fabric",color_discrete_sequence=px.colors.qualitative.Safe,title="Fabric Preference")
        fig8.update_traces(textposition="outside"); fig8.update_layout(height=290,showlegend=False,margin=dict(t=40,b=5,l=5,r=5),xaxis_title="")
        st.plotly_chart(fig8,use_container_width=True)
    with f2:
        coldf=df["color_preference"].value_counts().reset_index(); coldf.columns=["Color","Count"]
        coldf["Color"]=coldf["Color"].str.replace("_"," ")
        fig9=px.bar(coldf,x="Color",y="Count",text="Count",color="Color",
                    color_discrete_sequence=["#F4C0D1","#E24B4A","#534AB7","#B4B2A9","#2C2C2A","#BA7517"],title="Colour Preference")
        fig9.update_traces(textposition="outside"); fig9.update_layout(height=290,showlegend=False,margin=dict(t=40,b=5,l=5,r=5),xaxis_title="")
        st.plotly_chart(fig9,use_container_width=True)

    with st.expander("📋 Raw data (first 100 rows)"):
        st.dataframe(df.head(100),use_container_width=True)
        st.download_button("Download filtered CSV",df.to_csv(index=False).encode(),"zaria_filtered.csv","text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — DIAGNOSTIC
# ─────────────────────────────────────────────────────────────────────────────
elif page == PAGES[2]:
    st.title("🔍 Diagnostic Analysis")
    df = load_data()
    enc = _encode(df)

    st.markdown("<div class='sec'>Psychographic Correlation Heatmap</div>",unsafe_allow_html=True)
    cc=[c+"_enc" for c in ORDINAL_MAPS if c+"_enc" in enc.columns]
    cl=[c.replace("_enc","").replace("_"," ").title() for c in cc]
    cm=enc[cc].corr().round(2); cm.index=cl; cm.columns=cl
    fig_h,ax=plt.subplots(figsize=(10,5))
    sns.heatmap(cm,annot=True,fmt=".2f",cmap="RdYlGn",center=0,ax=ax,linewidths=0.5,annot_kws={"size":9})
    ax.set_title("Correlation Matrix — Ordinal Features",fontsize=12,pad=8)
    plt.tight_layout(); st.pyplot(fig_h,use_container_width=True); plt.close()
    st.markdown("<div class='ibox'>📌 Income, price sensitivity, and brand openness form the strongest correlation cluster — jointly predict customer value.</div>",unsafe_allow_html=True)

    st.markdown("<div class='sec'>Cross-Tab Explorer</div>",unsafe_allow_html=True)
    cats=["region","city_tier","occupation","fashion_identity","price_sensitivity","brand_openness",
          "online_purchase_confidence","discovery_channel","conversion_trigger","discount_preference",
          "fabric_preference","color_preference","purchase_frequency","zaria_interest_label"]
    cx1,cx2=st.columns(2)
    xc=cx1.selectbox("Row variable",cats,index=0)
    yc=cx2.selectbox("Column variable",cats,index=13)
    if xc!=yc:
        ct=pd.crosstab(df[xc],df[yc],normalize="index").round(3)*100
        ct.index=ct.index.astype(str).str.replace("_"," "); ct.columns=ct.columns.astype(str).str.replace("_"," ")
        fig_ct=px.imshow(ct,text_auto=".0f",aspect="auto",color_continuous_scale="Blues",
                         title=f"{xc.replace('_',' ').title()} × {yc.replace('_',' ').title()} (row %)",labels=dict(color="%"))
        fig_ct.update_layout(height=380,margin=dict(t=50,b=5,l=10,r=10))
        st.plotly_chart(fig_ct,use_container_width=True)

    st.markdown("<div class='sec'>Brand Openness → Interest Rate</div>",unsafe_allow_html=True)
    bo_o=["Very_Loyal_One_Brand","Loyal_But_Open","Multi_Brand_Shopper","No_Brand_Preference"]
    bo_int=df[df["zaria_interest_label"]=="Interested"]["brand_openness"].value_counts()
    bo_tot=df["brand_openness"].value_counts()
    bo_df=pd.DataFrame({"Segment":[b.replace("_"," ") for b in bo_o],
                         "Interest%":[bo_int.get(b,0)/max(bo_tot.get(b,1),1)*100 for b in bo_o]})
    fig_bo=px.bar(bo_df,x="Segment",y="Interest%",color="Interest%",
                  color_continuous_scale=["#FCEBEB","#1D9E75"],text="Interest%",title="% Interested by Brand Openness")
    fig_bo.update_traces(texttemplate="%{text:.1f}%",textposition="outside")
    fig_bo.update_layout(height=330,coloraxis_showscale=False,margin=dict(t=50,b=5,l=10,r=10),xaxis_title="",yaxis_title="%")
    st.plotly_chart(fig_bo,use_container_width=True)

    st.markdown("<div class='sec'>Income Band vs Annual Spend</div>",unsafe_allow_html=True)
    inc_o=["Below_20K","20K_40K","40K_70K","70K_120K","Above_120K"]
    df_sp=df.dropna(subset=["monthly_income_band"]).copy()
    df_sp=df_sp[df_sp["monthly_income_band"].isin(inc_o)].copy()
    df_sp["monthly_income_band"]=pd.Categorical(df_sp["monthly_income_band"],categories=inc_o,ordered=True)
    fig_sp=px.box(df_sp,x="monthly_income_band",y="estimated_annual_spend",color="zaria_interest_label",
                  color_discrete_map={"Interested":"#1D9E75","Neutral":"#FFC107","Not_Interested":"#E24B4A"},
                  title="Annual Spend by Income & Interest",
                  labels={"monthly_income_band":"Income Band","estimated_annual_spend":"Est. Annual Spend (₹)"})
    fig_sp.update_layout(height=390,margin=dict(t=50,b=5,l=10,r=10))
    st.plotly_chart(fig_sp,use_container_width=True)

    st.markdown("<div class='sec'>Conversion Trigger Effectiveness</div>",unsafe_allow_html=True)
    ct_eff=(df.groupby("conversion_trigger")["zaria_interest_label"]
              .apply(lambda x:(x=="Interested").sum()/len(x)*100).round(1)
              .sort_values(ascending=False).reset_index())
    ct_eff.columns=["Trigger","Interest %"]; ct_eff["Trigger"]=ct_eff["Trigger"].str.replace("_"," ")
    fig_cte=px.bar(ct_eff,x="Interest %",y="Trigger",orientation="h",color="Interest %",
                   color_continuous_scale=["#E6F1FB","#042C53"],text="Interest %",title="% Interested by Conversion Trigger")
    fig_cte.update_traces(texttemplate="%{text:.1f}%",textposition="outside")
    fig_cte.update_layout(height=370,coloraxis_showscale=False,margin=dict(t=50,b=5,l=10,r=10),yaxis_title="")
    st.plotly_chart(fig_cte,use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
elif page == PAGES[3]:
    st.title("👥 Customer Clustering")
    st.caption("K-Means segmentation — Elbow · Silhouette · PCA · Cluster Playbook")

    with st.spinner("Computing elbow curves…"):
        ine,sil=_elbow_data()

    k_range=list(range(2,10))
    e1,e2=st.columns(2)
    with e1:
        fig_el=go.Figure(); fig_el.add_trace(go.Scatter(x=k_range,y=ine,mode="lines+markers",line=dict(color="#1D9E75",width=2),marker=dict(size=8)))
        fig_el.update_layout(title="Elbow Curve",xaxis_title="k",yaxis_title="Inertia",height=280,margin=dict(t=40,b=5,l=10,r=10))
        st.plotly_chart(fig_el,use_container_width=True)
    with e2:
        fig_sil=go.Figure(); fig_sil.add_trace(go.Scatter(x=k_range,y=sil,mode="lines+markers",line=dict(color="#378ADD",width=2),marker=dict(size=8)))
        fig_sil.add_vline(x=6,line_dash="dash",line_color="red",annotation_text="k=6 optimal")
        fig_sil.update_layout(title="Silhouette Score",xaxis_title="k",yaxis_title="Silhouette",height=280,margin=dict(t=40,b=5,l=10,r=10))
        st.plotly_chart(fig_sil,use_container_width=True)

    n_clust=st.slider("Number of clusters",2,9,6)

    with st.spinner("Running K-Means…"):
        km,sc_km,cf=_train_cluster(n_clust)

    df=load_data(); enc=_encode(df)
    X_raw=enc[[c for c in cf if c in enc.columns]].fillna(0).values
    Xs=sc_km.transform(X_raw)
    labels=km.predict(Xs)
    sil_val=silhouette_score(Xs,labels)

    df=df.copy()
    df["cluster_id"]=labels
    df["cluster_name"]=df["cluster_id"].map({i:CLUSTER_NAMES.get(i,f"Cluster {i}") for i in range(n_clust)})
    st.success(f"Silhouette Score: **{sil_val:.3f}**")

    pca2=PCA(n_components=2,random_state=42); X_pca=pca2.fit_transform(Xs)
    st.markdown("<div class='sec'>Cluster Map (PCA 2-D)</div>",unsafe_allow_html=True)
    pca_df=pd.DataFrame({"PC1":X_pca[:,0],"PC2":X_pca[:,1],"Cluster":df["cluster_name"],
                          "Brand Openness":df["brand_openness"],"Fashion Identity":df["fashion_identity"]})
    fig_pca=px.scatter(pca_df,x="PC1",y="PC2",color="Cluster",opacity=0.65,
                       color_discrete_sequence=C_COLORS[:n_clust],
                       hover_data=["Brand Openness","Fashion Identity"],title="PCA 2-D Cluster Map")
    fig_pca.update_traces(marker=dict(size=5))
    fig_pca.update_layout(height=430,margin=dict(t=50,b=5,l=10,r=10))
    st.plotly_chart(fig_pca,use_container_width=True)

    st.markdown("<div class='sec'>Cluster Size</div>",unsafe_allow_html=True)
    sz=df["cluster_name"].value_counts().reset_index(); sz.columns=["Cluster","Count"]
    fig_sz=px.bar(sz,x="Cluster",y="Count",color="Cluster",color_discrete_sequence=C_COLORS[:n_clust],text="Count",title="Customers per Cluster")
    fig_sz.update_traces(textposition="outside"); fig_sz.update_layout(height=300,showlegend=False,margin=dict(t=50,b=5,l=10,r=10),xaxis_title="")
    st.plotly_chart(fig_sz,use_container_width=True)

    st.markdown("<div class='sec'>Cluster Profiles & Marketing Playbook</div>",unsafe_allow_html=True)
    prof_cols=["price_sensitivity","brand_openness","online_purchase_confidence","fashion_identity","purchase_frequency","zaria_interest_label"]
    cmode=df.groupby("cluster_name")[prof_cols].agg(lambda x:x.mode().iloc[0]).reset_index()
    icons=["🟢","🔵","🟡","🟣","🔴","⚫"]
    for i,row in cmode.iterrows():
        cn=row["cluster_name"]; cnt=(df["cluster_name"]==cn).sum()
        offer,ch=CLUSTER_OFFERS.get(cn,("Custom offer","Mixed"))
        with st.expander(f"{icons[i%len(icons)]} **{cn}** — {cnt} customers ({cnt/len(df)*100:.0f}%)"):
            a,b,c_=st.columns(3)
            a.metric("Price Sensitivity",row["price_sensitivity"].replace("_"," "))
            b.metric("Brand Openness",row["brand_openness"].replace("_"," "))
            c_.metric("Purchase Frequency",row["purchase_frequency"].replace("_"," "))
            d_,e_,f_=st.columns(3)
            d_.metric("Fashion Identity",row["fashion_identity"].replace("_"," "))
            e_.metric("Online Confidence",row["online_purchase_confidence"].replace("_"," "))
            f_.metric("Interest Label",str(row["zaria_interest_label"]))
            st.markdown(f"**Offer →** {offer} | **Channel →** {ch}")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — ARM
# ─────────────────────────────────────────────────────────────────────────────
elif page == PAGES[4]:
    st.title("🔗 Association Rule Mining")
    st.caption("Apriori — Support · Confidence · Lift · Network Graph · Bundle Recommendations")

    df=load_data()
    c1,c2,c3,c4=st.columns(4)
    min_sup  =c1.slider("Min Support",   0.03,0.30,0.07,0.01)
    min_conf =c2.slider("Min Confidence",0.30,0.90,0.50,0.05)
    min_lift =c3.slider("Min Lift",      1.0, 3.0, 1.1, 0.1)
    region_f =c4.selectbox("Region",["All"]+sorted(df["region"].unique()))

    with st.spinner("Mining rules…"):
        rules_raw,n_rows=_run_arm(min_sup,min_conf,region_f)

    if rules_raw.empty:
        st.warning("No rules found. Try lowering Min Support or Confidence."); st.stop()

    rules=rules_raw[rules_raw["lift"]>=min_lift].copy()
    st.success(f"**{len(rules)}** rules on **{n_rows}** respondents (sup≥{min_sup}, conf≥{min_conf}, lift≥{min_lift})")

    k1,k2,k3,k4=st.columns(4)
    k1.metric("Total Rules",    len(rules))
    k2.metric("Max Lift",       f"{rules['lift'].max():.2f}")
    k3.metric("Avg Confidence", f"{rules['confidence'].mean():.2%}")
    k4.metric("Avg Support",    f"{rules['support'].mean():.3f}")

    st.markdown("<div class='sec'>Top Rules — sorted by Lift</div>",unsafe_allow_html=True)
    disp=rules.head(30).copy()
    disp.columns=["If customer has →","→ They also have","Support","Confidence","Lift"]
    disp["Support"]   =disp["Support"].map("{:.3f}".format)
    disp["Confidence"]=disp["Confidence"].map("{:.3f}".format)
    disp["Lift"]      =disp["Lift"].map("{:.2f}".format)
    st.dataframe(disp,use_container_width=True,height=360)
    st.download_button("Download Rules CSV",rules.to_csv(index=False).encode(),"zaria_arm_rules.csv","text/csv")

    st.markdown("<div class='sec'>Support × Confidence × Lift</div>",unsafe_allow_html=True)
    rules2=rules.copy(); rules2["rule"]=rules2["antecedents_str"]+" → "+rules2["consequents_str"]
    fig_sc=px.scatter(rules2,x="support",y="confidence",size="lift",color="lift",
                      color_continuous_scale="Greens",hover_data=["rule","lift"],
                      title="Support vs Confidence (bubble = Lift)",
                      labels={"support":"Support","confidence":"Confidence","lift":"Lift"})
    fig_sc.update_layout(height=400,margin=dict(t=50,b=5,l=10,r=10))
    st.plotly_chart(fig_sc,use_container_width=True)

    h1,h2=st.columns(2)
    with h1:
        fig_lh=px.histogram(rules,x="lift",nbins=20,color_discrete_sequence=["#1D9E75"],title="Lift Distribution")
        fig_lh.update_layout(height=280,margin=dict(t=40,b=5,l=10,r=10))
        st.plotly_chart(fig_lh,use_container_width=True)
    with h2:
        fig_ch=px.histogram(rules,x="confidence",nbins=20,color_discrete_sequence=["#378ADD"],title="Confidence Distribution")
        fig_ch.update_layout(height=280,margin=dict(t=40,b=5,l=10,r=10))
        st.plotly_chart(fig_ch,use_container_width=True)

    st.markdown("<div class='sec'>Association Network Graph (top 25 rules)</div>",unsafe_allow_html=True)
    top25=rules.head(25)
    G=nx.DiGraph()
    for _,row in top25.iterrows():
        G.add_edge(row["antecedents_str"],row["consequents_str"],weight=row["confidence"],lift=row["lift"])
    pos=nx.spring_layout(G,seed=42,k=2.5)
    ex,ey=[],[]
    for u,v in G.edges():
        x0,y0=pos[u]; x1,y1=pos[v]; ex+=[x0,x1,None]; ey+=[y0,y1,None]
    fig_net=go.Figure()
    fig_net.add_trace(go.Scatter(x=ex,y=ey,mode="lines",line=dict(width=1.2,color="#aaaaaa"),hoverinfo="none"))
    fig_net.add_trace(go.Scatter(x=[pos[n][0] for n in G.nodes()],y=[pos[n][1] for n in G.nodes()],
                                  mode="markers+text",marker=dict(size=[max(14,G.degree(n)*9) for n in G.nodes()],
                                  color="#1D9E75",line=dict(color="#fff",width=1.5)),
                                  text=list(G.nodes()),textposition="top center",textfont=dict(size=9),hoverinfo="text"))
    fig_net.update_layout(showlegend=False,height=480,title="Product Association Network",
                          xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                          yaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                          margin=dict(t=40,b=5,l=5,r=5))
    st.plotly_chart(fig_net,use_container_width=True)

    st.markdown("<div class='sec'>🛍️ Bundle Recommendations (top-quartile lift rules)</div>",unsafe_allow_html=True)
    q75=rules["lift"].quantile(0.75)
    bundles=rules[rules["lift"]>=q75].head(6)
    for _,r in bundles.iterrows():
        st.markdown(f"📦 **{r['antecedents_str']}** + **{r['consequents_str']}** | Confidence: `{float(r['confidence']):.0%}` | Lift: `{float(r['lift']):.2f}×`")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6 — CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────
elif page == PAGES[5]:
    st.title("🎯 Classification")
    st.caption("Accuracy · Precision · Recall · F1-Score · ROC-AUC · Feature Importance")

    with st.spinner("Training classifiers (SMOTE applied)…"):
        trained,results,X_te,y_te,le,feat_cols=_train_classifiers()

    classes=le.classes_

    st.markdown("<div class='sec'>Model Comparison</div>",unsafe_allow_html=True)
    mdf=pd.DataFrame({"Model":list(results.keys()),
                       "Accuracy": [results[m]["accuracy"]  for m in results],
                       "Precision":[results[m]["precision"] for m in results],
                       "Recall":   [results[m]["recall"]    for m in results],
                       "F1-Score": [results[m]["f1"]        for m in results]}).round(4)

    def hl(s): return ["background-color:#d4edda;font-weight:bold" if v==s.max() else "" for v in s]
    st.dataframe(mdf.style.apply(hl,subset=["Accuracy","Precision","Recall","F1-Score"]),use_container_width=True)

    ml=mdf.melt(id_vars="Model",var_name="Metric",value_name="Score")
    fig_cmp=px.bar(ml,x="Metric",y="Score",color="Model",barmode="group",text_auto=".3f",
                   color_discrete_sequence=["#1D9E75","#378ADD","#BA7517"],title="Accuracy · Precision · Recall · F1")
    fig_cmp.update_traces(textposition="outside")
    fig_cmp.update_layout(height=360,yaxis_range=[0,1.1],margin=dict(t=50,b=5,l=10,r=10))
    st.plotly_chart(fig_cmp,use_container_width=True)

    st.markdown("---")
    sel=st.selectbox("Select model for deep-dive",list(results.keys()))
    res=results[sel]; mdl=trained[sel]

    m1,m2,m3,m4=st.columns(4)
    m1.metric("Accuracy", f"{res['accuracy']:.4f}")
    m2.metric("Precision",f"{res['precision']:.4f}")
    m3.metric("Recall",   f"{res['recall']:.4f}")
    m4.metric("F1-Score", f"{res['f1']:.4f}")

    st.markdown("<div class='sec'>Confusion Matrix & ROC Curves</div>",unsafe_allow_html=True)
    cm_col,roc_col=st.columns(2)
    with cm_col:
        fig_cm,ax=plt.subplots(figsize=(5,4))
        sns.heatmap(res["cm"],annot=True,fmt="d",cmap="Greens",xticklabels=classes,yticklabels=classes,
                    ax=ax,linewidths=0.5,annot_kws={"size":13})
        ax.set_xlabel("Predicted",fontsize=11); ax.set_ylabel("Actual",fontsize=11)
        ax.set_title(f"Confusion Matrix — {sel}",fontsize=12)
        plt.tight_layout(); st.pyplot(fig_cm,use_container_width=True); plt.close()

    with roc_col:
        y_bin=label_binarize(y_te,classes=list(range(len(classes))))
        fig_roc=go.Figure()
        for i,cls in enumerate(classes):
            fpr,tpr,_=roc_curve(y_bin[:,i],res["y_prob"][:,i])
            roc_auc=auc(fpr,tpr)
            fig_roc.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",
                                          name=f"{cls} (AUC={roc_auc:.3f})",
                                          line=dict(color=["#1D9E75","#378ADD","#E24B4A"][i%3],width=2)))
        fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
                                      line=dict(dash="dash",color="gray",width=1),name="Random"))
        fig_roc.update_layout(title=f"ROC Curves (one-vs-rest) — {sel}",
                              xaxis_title="False Positive Rate",yaxis_title="True Positive Rate",
                              height=380,margin=dict(t=50,b=5,l=10,r=10))
        st.plotly_chart(fig_roc,use_container_width=True)

    st.markdown("<div class='sec'>Feature Importance</div>",unsafe_allow_html=True)
    imps=(mdl.feature_importances_ if hasattr(mdl,"feature_importances_")
          else np.abs(mdl.coef_).mean(axis=0) if hasattr(mdl,"coef_")
          else np.zeros(len(feat_cols)))
    clean=[c.replace("_enc","").replace("_"," ").title() for c in feat_cols]
    fi_df=pd.DataFrame({"Feature":clean,"Importance":imps}).sort_values("Importance",ascending=True).tail(20)
    fig_fi=px.bar(fi_df,x="Importance",y="Feature",orientation="h",color="Importance",
                  color_continuous_scale=["#9FE1CB","#085041"],text="Importance",title=f"Top-20 Feature Importances — {sel}")
    fig_fi.update_traces(texttemplate="%{text:.3f}",textposition="outside")
    fig_fi.update_layout(height=540,coloraxis_showscale=False,margin=dict(t=50,b=5,l=10,r=10),yaxis_title="")
    st.plotly_chart(fig_fi,use_container_width=True)
    st.markdown("<div class='ibox'>🔑 Top features = what drives purchase intent. These are your marketing brief — align copy, creatives and targeting around them.</div>",unsafe_allow_html=True)

    with st.expander("📋 Full Classification Report"):
        cr=classification_report(y_te,res["y_pred"],target_names=classes,output_dict=True)
        st.dataframe(pd.DataFrame(cr).T.round(3),use_container_width=True)

    st.markdown("<div class='sec'>Top 50 High-Probability Leads</div>",unsafe_allow_html=True)
    df_full=load_data()
    X_all=_feature_matrix(df_full)[0].fillna(0)
    rf=trained["Random Forest"]
    probs_all=rf.predict_proba(X_all)
    int_idx=list(classes).index("Interested") if "Interested" in classes else 0
    df_full=df_full.copy()
    df_full["interest_prob"]=probs_all[:,int_idx].round(3)
    df_full["predicted_label"]=le.inverse_transform(rf.predict(X_all))
    df_full["lead_priority"]=pd.cut(df_full["interest_prob"],bins=[0,0.40,0.70,1.01],
                                    labels=["Low Priority","Nurture","Hot Lead"])
    show=["age_group","region","city_tier","fashion_identity","brand_openness",
          "conversion_trigger","monthly_income_band","interest_prob","predicted_label","lead_priority"]
    show=[c for c in show if c in df_full.columns]
    st.dataframe(df_full.sort_values("interest_prob",ascending=False)[show].head(50).reset_index(drop=True),use_container_width=True)
    st.download_button("Download All Predictions",df_full[show].to_csv(index=False).encode(),"zaria_clf_predictions.csv","text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 7 — REGRESSION & CLV
# ─────────────────────────────────────────────────────────────────────────────
elif page == PAGES[6]:
    st.title("💰 Regression & Customer Lifetime Value")
    st.caption("Linear · Ridge · Random Forest Regressor — R² · RMSE · MAE · CLV Tiering")

    with st.spinner("Training regression models…"):
        trained_r,results_r,feat_cols_r,sc_r=_train_regressors()

    st.markdown("<div class='sec'>Model Comparison</div>",unsafe_allow_html=True)
    cdf=pd.DataFrame({"Model":list(results_r.keys()),
                       "RMSE ₹":[f"₹{results_r[m]['rmse']:,.0f}" for m in results_r],
                       "MAE ₹": [f"₹{results_r[m]['mae']:,.0f}"  for m in results_r],
                       "R²":    [f"{results_r[m]['r2']:.4f}"      for m in results_r]})
    st.dataframe(cdf,use_container_width=True)

    r2df=pd.DataFrame({"Model":list(results_r.keys()),"R² Score":[results_r[m]["r2"] for m in results_r]})
    fig_r2=px.bar(r2df,x="Model",y="R² Score",color="Model",
                  color_discrete_sequence=["#1D9E75","#378ADD","#BA7517"],
                  text_auto=".3f",title="R² Score Comparison")
    fig_r2.update_traces(textposition="outside")
    fig_r2.update_layout(height=290,showlegend=False,yaxis_range=[0,1],margin=dict(t=50,b=5,l=10,r=10))
    st.plotly_chart(fig_r2,use_container_width=True)

    sel=st.selectbox("Select model for deep-dive",list(results_r.keys()))
    res=results_r[sel]
    m1,m2,m3=st.columns(3)
    m1.metric("RMSE",f"₹{res['rmse']:,.0f}"); m2.metric("MAE",f"₹{res['mae']:,.0f}"); m3.metric("R²",f"{res['r2']:.4f}")

    st.markdown("<div class='sec'>Actual vs Predicted</div>",unsafe_allow_html=True)
    ap=pd.DataFrame({"Actual ₹":res["y_actual"],"Predicted ₹":res["y_pred"]})
    ap=ap[ap["Actual ₹"]<=ap["Actual ₹"].quantile(0.97)]
    fig_ap=px.scatter(ap,x="Actual ₹",y="Predicted ₹",opacity=0.4,color_discrete_sequence=["#1D9E75"],title=f"Actual vs Predicted — {sel}")
    mx=max(ap["Actual ₹"].max(),ap["Predicted ₹"].max())
    fig_ap.add_trace(go.Scatter(x=[0,mx],y=[0,mx],mode="lines",line=dict(dash="dash",color="red",width=1.5),name="Perfect fit"))
    fig_ap.update_layout(height=400,margin=dict(t=50,b=5,l=10,r=10))
    st.plotly_chart(fig_ap,use_container_width=True)

    st.markdown("<div class='sec'>Residual Analysis</div>",unsafe_allow_html=True)
    ap["Residual ₹"]=ap["Predicted ₹"]-ap["Actual ₹"]
    r1,r2=st.columns(2)
    with r1:
        fig_rs=px.scatter(ap,x="Predicted ₹",y="Residual ₹",opacity=0.4,color_discrete_sequence=["#378ADD"],title="Residuals vs Predicted")
        fig_rs.add_hline(y=0,line_dash="dash",line_color="red"); fig_rs.update_layout(height=300,margin=dict(t=50,b=5,l=10,r=10))
        st.plotly_chart(fig_rs,use_container_width=True)
    with r2:
        fig_rh=px.histogram(ap,x="Residual ₹",nbins=30,color_discrete_sequence=["#BA7517"],title="Residual Distribution")
        fig_rh.update_layout(height=300,margin=dict(t=50,b=5,l=10,r=10))
        st.plotly_chart(fig_rh,use_container_width=True)

    st.markdown("<div class='sec'>Feature Importance — Random Forest Regressor</div>",unsafe_allow_html=True)
    rf_mdl,_=trained_r["Random Forest Reg"]
    clean=[c.replace("_enc","").replace("_"," ").title() for c in feat_cols_r]
    fi_df=pd.DataFrame({"Feature":clean,"Importance":rf_mdl.feature_importances_}).sort_values("Importance",ascending=True).tail(15)
    fig_fi=px.bar(fi_df,x="Importance",y="Feature",orientation="h",color="Importance",
                  color_continuous_scale=["#FAC775","#412402"],text="Importance",title="Top-15 Spend Predictors")
    fig_fi.update_traces(texttemplate="%{text:.3f}",textposition="outside")
    fig_fi.update_layout(height=460,coloraxis_showscale=False,margin=dict(t=50,b=5,l=10,r=10),yaxis_title="")
    st.plotly_chart(fig_fi,use_container_width=True)

    st.markdown("<div class='sec'>CLV Tiering & Playbook</div>",unsafe_allow_html=True)
    df_full=load_data()
    X_all=_feature_matrix(df_full)[0].fillna(0)
    df_full=df_full.copy()
    df_full["pred_spend"]=np.expm1(rf_mdl.predict(X_all)).round(-1)
    p80=df_full["pred_spend"].quantile(0.80); p30=df_full["pred_spend"].quantile(0.30)
    df_full["clv_tier"]=pd.cut(df_full["pred_spend"],bins=[0,p30,p80,1e9],labels=["Standard","Mid-Value","VIP"])

    t1,t2=st.columns(2)
    with t1:
        tc=df_full["clv_tier"].value_counts().reset_index(); tc.columns=["Tier","Count"]
        fig_tc=px.pie(tc,names="Tier",values="Count",color_discrete_sequence=["#1D9E75","#378ADD","#888780"],title="CLV Tier Distribution",hole=0.4)
        fig_tc.update_layout(height=290,margin=dict(t=50,b=5,l=10,r=10))
        st.plotly_chart(fig_tc,use_container_width=True)
    with t2:
        ts=df_full.groupby("clv_tier")["pred_spend"].mean().round(0).reset_index(); ts.columns=["Tier","Avg ₹"]
        fig_ts=px.bar(ts,x="Tier",y="Avg ₹",color="Tier",color_discrete_sequence=["#1D9E75","#378ADD","#888780"],
                      text="Avg ₹",title="Avg Predicted Spend by Tier")
        fig_ts.update_traces(texttemplate="₹%{text:,.0f}",textposition="outside")
        fig_ts.update_layout(height=290,showlegend=False,margin=dict(t=50,b=5,l=10,r=10))
        st.plotly_chart(fig_ts,use_container_width=True)

    v1,v2,v3=st.columns(3)
    with v1: st.markdown(f"<div class='ibox'><b>🏆 VIP (top 20%)</b><br>Spend > ₹{p80:,.0f}<br>Count: {(df_full['clv_tier']=='VIP').sum()}<br><br>✅ Free express delivery<br>✅ Personal stylist WhatsApp<br>✅ Early collection preview</div>",unsafe_allow_html=True)
    with v2: st.markdown(f"<div class='wbox'><b>🥈 Mid-Value (50%)</b><br>₹{p30:,.0f}–₹{p80:,.0f}<br>Count: {(df_full['clv_tier']=='Mid-Value').sum()}<br><br>✅ Email campaigns<br>✅ Instagram content<br>✅ Seasonal discounts</div>",unsafe_allow_html=True)
    with v3: st.markdown(f"<div class='ibox' style='background:#f8f9fa;border-color:#dee2e6'><b>📢 Standard (30%)</b><br>Spend < ₹{p30:,.0f}<br>Count: {(df_full['clv_tier']=='Standard').sum()}<br><br>✅ WhatsApp broadcast<br>✅ Festival announcements<br>✅ No paid retargeting</div>",unsafe_allow_html=True)

    show_cols=["age_group","region","city_tier","fashion_identity","brand_openness","monthly_income_band","pred_spend","clv_tier"]
    show_cols=[c for c in show_cols if c in df_full.columns]
    with st.expander("🏆 Top 20 Highest CLV Customers"):
        st.dataframe(df_full.sort_values("pred_spend",ascending=False)[show_cols].head(20).reset_index(drop=True),use_container_width=True)
    st.download_button("Download CLV Rankings",df_full[show_cols].to_csv(index=False).encode(),"zaria_clv.csv","text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 8 — NEW CUSTOMER PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────
elif page == PAGES[7]:
    st.title("🆕 New Customer Predictor")
    st.caption("Upload new survey responses → predict interest · cluster · spend · offer · channel")

    TEMPLATE_ROW={
        "age_group":"25-34","region":"North_India","city_tier":"Metro",
        "occupation":"Salaried_Private","fashion_identity":"Fusion_Lover",
        "price_sensitivity":"Balanced","brand_openness":"Multi_Brand_Shopper",
        "online_purchase_confidence":"Fairly_Confident",
        "sustainability_consciousness":"Somewhat_Conscious",
        "purchase_frequency":"Every_2_3_Months",
        "preferred_shopping_channel":"Online_Marketplace",
        "discovery_channel":"Instagram_Reels",
        "conversion_trigger":"Customer_Reviews",
        "discount_preference":"Buy2_Get1_Bundle",
        "owns_kurti":1,"owns_salwar_suit":1,"owns_palazzo":0,"owns_indo_western":1,
        "owns_night_suit":0,"owns_bedding_set":0,"owns_saree":0,"owns_lehenga":0,
        "fabric_preference":"Pure_Cotton","color_preference":"Pastels",
        "monthly_income_band":"40K_70K",
    }

    st.markdown("<div class='sec'>Step 1 — Download template</div>",unsafe_allow_html=True)
    tpl=pd.DataFrame([TEMPLATE_ROW])
    st.download_button("📥 Download CSV Template (25 columns)",tpl.to_csv(index=False).encode(),"zaria_template.csv","text/csv")
    st.caption("Fill the template with new survey responses and upload below.")

    st.markdown("<div class='sec'>Step 2 — Upload data</div>",unsafe_allow_html=True)
    uploaded=st.file_uploader("Upload CSV",type=["csv"])

    if uploaded is None:
        st.info("👆 Upload a CSV to get predictions. Preview of output format:")
        st.dataframe(pd.DataFrame({
            "interest_probability":[0.87,0.43,0.21],
            "predicted_interest":["Interested","Neutral","Not_Interested"],
            "lead_priority":["Hot Lead","Nurture","Low Priority"],
            "cluster_assigned":["Urban Fusion Millennial","Festival Splurger","Budget-Conscious Student"],
            "pred_annual_spend ₹":[34500,12000,4200],
            "recommended_offer":["Buy2Get1 Indo-western bundle","Festival Sale 28% off","₹150 off first order"],
            "recommended_channel":["Instagram Reels + D2C","WhatsApp + Local retail","Instagram + Social commerce"],
        }),use_container_width=True)
        st.stop()

    try:
        df_new=pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Cannot read file: {e}"); st.stop()

    st.markdown("<div class='sec'>Step 3 — Validation</div>",unsafe_allow_html=True)
    errors,warns=validate_upload(df_new)
    for e in errors: st.error(f"❌ {e}")
    if errors: st.stop()
    st.success(f"✅ {len(df_new)} rows · {len(df_new.columns)} columns — passed")
    for w in warns: st.warning(f"⚠️ {w}")

    with st.expander("Preview uploaded data"):
        st.dataframe(df_new.head(10),use_container_width=True)

    st.markdown("<div class='sec'>Step 4 — Predictions</div>",unsafe_allow_html=True)
    out=df_new.copy()

    with st.spinner("Running models…"):
        # ── Classification (use cached trained model) ─────────────────────────
        trained_c,_,_,_,le_c,feat_cols_c=_train_classifiers()
        rf_c=trained_c["Random Forest"]
        enc_new=_encode(df_new)
        X_clf=np.zeros((len(df_new),len(feat_cols_c)))
        for i,c in enumerate(feat_cols_c):
            if c in enc_new.columns: X_clf[:,i]=enc_new[c].fillna(0).values
        probs_c=rf_c.predict_proba(X_clf)
        preds_c=rf_c.predict(X_clf)
        int_idx=list(le_c.classes_).index("Interested") if "Interested" in le_c.classes_ else 0
        out["interest_probability"]=probs_c[:,int_idx].round(3)
        out["predicted_interest"]=le_c.inverse_transform(preds_c)
        out["lead_priority"]=pd.cut(out["interest_probability"],
                                     bins=[0,0.40,0.70,1.01],
                                     labels=["Low Priority","Nurture","Hot Lead"])

        # ── Regression ────────────────────────────────────────────────────────
        trained_r,_,feat_cols_r,_=_train_regressors()
        rf_r,_=trained_r["Random Forest Reg"]
        X_reg=np.zeros((len(df_new),len(feat_cols_r)))
        for i,c in enumerate(feat_cols_r):
            if c in enc_new.columns: X_reg[:,i]=enc_new[c].fillna(0).values
        out["pred_annual_spend"]=np.expm1(rf_r.predict(X_reg)).round(-1)

        # ── Clustering ────────────────────────────────────────────────────────
        km_c,sc_km_c,cf_c=_train_cluster(6)
        X_km=np.zeros((len(df_new),len(cf_c)))
        for i,c in enumerate(cf_c):
            if c in enc_new.columns: X_km[:,i]=enc_new[c].fillna(0).values
        lbl_new=km_c.predict(sc_km_c.transform(X_km))
        out["cluster_assigned"]=[CLUSTER_NAMES.get(l,f"Cluster {l}") for l in lbl_new]
        out["recommended_offer"]=out["cluster_assigned"].map(lambda x:CLUSTER_OFFERS.get(x,("Custom offer","—"))[0])
        out["recommended_channel"]=out["cluster_assigned"].map(lambda x:CLUSTER_OFFERS.get(x,("—","Mixed"))[1])
        if "conversion_trigger" in df_new.columns:
            out["key_trigger"]=df_new["conversion_trigger"].str.replace("_"," ")

    # ── Summary ────────────────────────────────────────────────────────────────
    hot =(out["lead_priority"]=="Hot Lead").sum()
    nurt=(out["lead_priority"]=="Nurture").sum()
    low =(out["lead_priority"]=="Low Priority").sum()
    avgs=out["pred_annual_spend"].mean()
    k1,k2,k3,k4=st.columns(4)
    k1.metric("🔥 Hot Leads",    int(hot))
    k2.metric("🌱 Nurture",      int(nurt))
    k3.metric("📉 Low Priority", int(low))
    k4.metric("💰 Avg Pred Spend",f"₹{avgs:,.0f}")

    p1,p2=st.columns(2)
    with p1:
        pri=out["lead_priority"].value_counts().reset_index(); pri.columns=["Priority","Count"]
        fig_p=px.pie(pri,names="Priority",values="Count",color_discrete_sequence=["#1D9E75","#FFC107","#E24B4A"],title="Lead Priority",hole=0.4)
        fig_p.update_layout(height=280,margin=dict(t=50,b=5,l=5,r=5))
        st.plotly_chart(fig_p,use_container_width=True)
    with p2:
        cl=out["cluster_assigned"].value_counts().reset_index(); cl.columns=["Cluster","Count"]
        fig_c=px.bar(cl,x="Cluster",y="Count",color="Cluster",color_discrete_sequence=C_COLORS,text="Count",title="Cluster Distribution")
        fig_c.update_traces(textposition="outside"); fig_c.update_layout(height=280,showlegend=False,margin=dict(t=50,b=5,l=5,r=5),xaxis_title="")
        st.plotly_chart(fig_c,use_container_width=True)

    hot_rows=out[out["lead_priority"]=="Hot Lead"].head(5)
    if not hot_rows.empty:
        st.markdown("<div class='sec'>🔥 Hot Leads — Act Now</div>",unsafe_allow_html=True)
        for idx,row in hot_rows.iterrows():
            with st.expander(f"Customer #{idx+1} — Prob: {row.get('interest_probability',0):.0%} | Cluster: {row.get('cluster_assigned','—')}"):
                a,b=st.columns(2)
                a.metric("Interest Probability",f"{row.get('interest_probability',0):.0%}")
                b.metric("Predicted Annual Spend",f"₹{row.get('pred_annual_spend',0):,.0f}")
                st.markdown(f"**Cluster:** {row.get('cluster_assigned','—')}")
                st.markdown(f"**Offer:** {row.get('recommended_offer','—')}")
                st.markdown(f"**Channel:** {row.get('recommended_channel','—')}")
                if "key_trigger" in row: st.markdown(f"**Trigger:** {row['key_trigger']}")

    st.markdown("<div class='sec'>Full Results Table</div>",unsafe_allow_html=True)
    pred_cols=["interest_probability","predicted_interest","lead_priority","cluster_assigned",
               "pred_annual_spend","recommended_offer","recommended_channel"]
    pred_cols=[c for c in pred_cols if c in out.columns]
    st.dataframe(out[pred_cols].reset_index(drop=True),use_container_width=True)

    all_cols=list(df_new.columns)+[c for c in pred_cols if c not in df_new.columns]
    st.download_button("📥 Download Enriched Predictions CSV",out[all_cols].to_csv(index=False).encode(),"zaria_predictions.csv","text/csv")
    st.markdown("<div class='ibox'>✅ Enriched CSV contains all 25 original columns + interest probability · lead priority · cluster · predicted spend · recommended offer & channel. Import into your CRM or WhatsApp tool.</div>",unsafe_allow_html=True)
