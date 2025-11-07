# Projet : Détection de fraude bancaire

## Objectif du projet

Ce projet, intitulé **fraude-bancaire-ML**, vise à **détecter les transactions frauduleuses** dans un dataset bancaire fortement déséquilibré.
Il combine des techniques de prétraitement, feature engineering, gestion du déséquilibre (SMOTE, undersampling), et sélection de variables.

Plusieurs modèles de machine learning et deep learning sont comparés : IsolationForest, XGBoost, et AutoEncoder, avec une interprétation des résultats via SHAP.

Un dashboard Streamlit professionnel permet d’explorer le dataset, visualiser les distributions et effectuer des prédictions sur de nouvelles transactions.

---

## Compétences développées

- Gestion du déséquilibre des classes (SMOTE, undersampling)
- Sélection et ingénierie des variables
- Interprétabilité des modèles (SHAP)
- Modélisation avancée : IsolationForest, XGBoost, AutoEncoder
- Visualisation et analyse exploratoire des distributions (EDA)

---

## Méthodologie

1. **Analyse exploratoire (EDA)**  
   - Étude des distributions (`Amount`, `Time`, `Class`)
   - Détection des outliers et corrélations  
   - Visualisation des patterns entre `Amount` et `Hour`  

2. **Préparation des données**  
   - Normalisation des variables (`RobustScaler`)  
   - Création de features dérivées : `RisqueHoraire`, `RisqueMontant`  

3. **Gestion du déséquilibre**  
   - Techniques : SMOTE, RandomUnderSampler,SMOTEENN
   - Évaluation de l’impact sur la précision et le rappel  

4. **Modélisation**  
   - **XGBoost** : modèle supervisé performant pour la classification déséquilibrée  
   - **IsolationForest** : approche non supervisée pour la détection d’anomalies  
   - **AutoEncoder** : apprentissage non supervisé pour la reconstruction des transactions normales  

5. **Évaluation et interprétation**  
   - AUC, rappel, précision, F1-score  
   - Matrice de confusion  
   - Importance des variables avec **SHAP values**  

---

## Résultats principaux

- Le modèle **XGBoost** obtient la meilleure performance avec une AUC supérieure à 0.99.  
- La variable dérivée (`RisqueHoraire`) améliore la détection des fraudes rares.  
- Les interprétations SHAP confirment la pertinence des variables temporelles et monétaires.

---

## Structure du projet

fraude-bancaire-ML/
│
├── data/                   # Données brutes et nettoyées
├── notebooks/              # Analyses exploratoires et modélisation
├── models/                 # Modèles sauvegardés (XGBoost, AutoEncoder...)
├── src/                    # Scripts principaux du projet
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   └── features_engineering.py
├── README.md               # Présentation du projet
└── requirements.txt        # Dépendances du projet

---

## Auteur

**fabrice-creator**  
Projet de Data Science — Portfolio 2025

---

## Références

- Dataset : [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- Packages : `scikit-learn`, `xgboost`, `imbalanced-learn`, `shap`, `matplotlib`, `seaborn`,`pandas`,`numpy`,`joblib`,`pathlib`
