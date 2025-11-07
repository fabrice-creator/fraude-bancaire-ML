# =========================================================
# 💳 fraude-bancaire-ML — Dashboard Streamlit
# Auteur : fabrice-creator
# Objectif : Détection de fraude bancaire avec XGBoost, Isolation Forest & AutoEncoder
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from io import BytesIO
from pathlib import Path
from sklearn.preprocessing import RobustScaler

# =============================
# 🎨 CONFIGURATION GLOBALE
# =============================
st.set_page_config(
    page_title="Détection de Fraude Bancaire",
    page_icon="💳",
    layout="wide"
)

# Thème esthétique
st.markdown("""
    <style>
        .main {
            background-color: #f8f9fa;
        }
        h1, h2, h3 {
            color: #003366;
        }
        .stButton>button {
            background-color: #003366;
            color: white;
            border-radius: 10px;
            font-weight: 600;
        }
    </style>
""", unsafe_allow_html=True)

# =============================
# 🧠 FONCTIONS UTILES
# =============================

@st.cache_resource

def load_model(model_choice,sampling_method):
    
    model_path = Path('..') / 'models'/ 'modeling_artifacts.pkl'
    results = joblib.load(model_path)
    try:
        if model_choice == "XGBoost":
            model = results['xgb_models'][sampling_method]
            return model
        elif model_choice == "Isolation Forest":
            model = results['iso_forest']
            return model
        else:
            model = results['autoencoder']
            return model
    except FileNotFoundError:
        st.error("❌ Modèle introuvable. Assurez-vous que le dossier 'models/' contient les fichiers nécessaires.")
        return None
    
def feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des features temporelles et statistiques."""
    df = data.copy()
    df = df.dropna()
    df = df.drop_duplicates()
    
    df['Hour'] = (df['Time'] / 3600)%24
    df["LogAmount"] = np.log1p(df["Amount"])
    df["Sin_hour"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Cos_hour"] = np.cos(2 * np.pi * df["Hour"] / 24)

    # Feature d'anomalie sur le montant
    df["Amount_zscore"] = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()

    # Risque horaire et par montant
    df["RisqueHoraire"] = df["Hour"].map(df.groupby("Hour", observed=False)["Class"].mean())

    bins = [0, 10, 50, 100, 500, 1000, 5000, 20000]
    df["AmountBin"] = pd.cut(df["Amount"], bins=bins)
    df["RisqueMontant"] = df["AmountBin"].map(df.groupby("AmountBin", observed=False)["Class"].mean())

    df["IsNight"] = ((df["Hour"] < 6) | (df["Hour"] > 22)).astype(int)
    df.drop(["Time", "Amount"], axis=1, inplace=True, errors="ignore")

    return df

def predict_fraud(model, model_choice, data):
    """
    Fait une prédiction selon le type de modèle sélectionné.
    """
    try:
        # Cas AutoEncoder (reconstruction)
        if model_choice.lower() == "autoencoder":
            reconstructions = model.predict(data)
            if reconstructions.shape != data.shape:
                st.error(f"Incompatibilité des dimensions : données = {data.shape}, reconstructions = {reconstructions.shape}")
                return None
            mse = np.mean(np.square(data - reconstructions), axis=1)
            preds = np.where(mse > np.mean(mse) + 2*np.std(mse), 1, 0)  # seuil simple
            return preds

        # Cas IsolationForest
        elif model_choice.lower() == "isolation forest":
            preds = model.predict(data)
            preds = np.where(preds == -1, 1, 0)  # -1 = anomalie -> 1 = fraude
            return preds

        # Cas XGBoost ou modèle de classification
        elif model_choice.lower()== "xgboost":
            if hasattr(model, "predict_proba"):
                preds_proba = model.predict_proba(data)[:, 1]
                preds = np.where(preds_proba > 0.5, 1, 0)
            else:
                preds = model.predict(data)
            return preds

        else:
            st.warning(f"Type de modèle '{model_choice}' non reconnu.")
            return None

    except Exception as e:
        st.error(f"Erreur lors de la prédiction : {e}")
        return None



def plot_distribution(df):
    """Affiche la distribution du montant selon la fraude"""
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x="Class", y="Amount", hue="Class", ax=ax, palette="Set2")
    ax.set_title("Distribution du montant par type de transaction")
    
    return fig


def plot_correlation(df):
    # 📉 Visualisation 2 : Corrélation
    st.subheader("🔗 Corrélation entre variables")
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(corr, cmap="Blues", center=0, annot=False, ax=ax)
    st.pyplot(fig)


def to_csv_download(df):
    """Permet le téléchargement du dataframe prédit"""
    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()

# =============================
# 🧭 BARRE LATÉRALE
# =============================

st.sidebar.title("⚙️ Paramètres")
model_choice = st.sidebar.selectbox("Choisir un modèle :", ["XGBoost", "Isolation Forest", "AutoEncoder"])
if model_choice == "XGBoost":
    sampling_method = st.sidebar.selectbox("Choisir une méthode d'échantillonage :", ['SMOTE', 'Random UnderSampling', 'SMOTE + ENN', 'SMOTE + Tomek', 'Original'])
uploaded_file = st.sidebar.file_uploader("📂 Importer un fichier CSV :", type=["csv"])

# =============================
# 🏦 CONTENU PRINCIPAL
# =============================

st.title("💳 Détection de Fraude Bancaire avec Machine Learning")
st.markdown("""
Ce tableau de bord permet de détecter les transactions suspectes à partir de modèles 
de Machine Learning tels que **XGBoost**, **Isolation Forest** et **AutoEncoder**.
""")

if uploaded_file:
    
    data = pd.read_csv(uploaded_file)
    
    st.subheader("Aperçu des données importées")
    st.dataframe(data.head())
    
    st.subheader("📊 Distribution des montants")
    fig = px.histogram(data, x="Amount", nbins=20, title="Distribution des montants", color_discrete_sequence=["#0083B8"])
    st.plotly_chart(fig, use_container_width=True)

    # Prétraitement des données
    df = data.copy()
    df = feature_engineering(df)

    df = df[['RisqueHoraire', 'V14', 'V12', 'V10', 'V17', 'V3', 'V11', 'V4', 'V16', 'V2','V7','V18','V9','V20','V1','V6','V8','V19','V27','V5','V21','Class']]
    X = df.drop("Class", axis=1)
    y = df["Class"]
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # Chargement du modèle
    model = load_model(model_choice,sampling_method = None if model_choice != "XGBoost" else sampling_method)

    if model is not None:
        with st.spinner("🔍 Prédiction en cours..."):
            preds = predict_fraud(model, model_choice, X_scaled)
            df["Fraude"] = preds

        st.success(f"✅ Détection terminée : {df['Fraude'].sum()} fraudes détectées sur {len(df)} transactions")

        # Résumé statistique
        col1, col2, col3 = st.columns(3)
        col1.metric("Total transactions", len(df))
        col2.metric("Transactions frauduleuses", df['Fraude'].sum())
        col3.metric("Pourcentage de fraude", f"{100 * df['Fraude'].mean():.2f}%")

        # Visualisation
        st.subheader("📊 Analyse des transactions")
        st.pyplot(plot_distribution(data))
        plot_correlation(df)
        

        # Téléchargement
        st.download_button(
            label="📥 Télécharger les résultats",
            data=to_csv_download(df),
            file_name="fraude_predictions.csv",
            mime="text/csv"
        )

else:
    st.info("⬆️ Importez un fichier CSV pour commencer l'analyse.")

# =============================
# 📌 FOOTER
# =============================
st.markdown("""
---
👨‍💻 Développé par **[fabrice-creator](https://github.com/fabrice-creator)**  
📁 Projet : `fraude-bancaire-ML`  
🧠 Modèles utilisés : XGBoost, IsolationForest, AutoEncoder  
""")
