import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from collections import Counter
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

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

# Split et encodage

def prepare_data(df: pd.DataFrame):
    """Split train/val/test et scaling/encoding."""
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, stratify=y_temp, random_state=42)

    num_cols = X_train.select_dtypes(include=["float64", "int64"]).columns.tolist()
    cat_cols = ["AmountBin", "RisqueMontant"]
    num_cols = [col for col in num_cols if col not in cat_cols]

    preprocessor = ColumnTransformer([
        ("num", RobustScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols)
    ])

    X_train_scaled = preprocessor.fit_transform(X_train)
    X_val_scaled = preprocessor.transform(X_val)
    X_test_scaled = preprocessor.transform(X_test)

    return (X_train_scaled, X_val_scaled, X_test_scaled,
            y_train, y_val, y_test,
            preprocessor.get_feature_names_out(), preprocessor)
    
    
# Rééchantillonnage

def resample_datasets(X, y):
    """Compare plusieurs techniques de rééchantillonnage."""
    sampling_techniques = {
        "SMOTE": SMOTE(random_state=42),
        "RandomUnderSampler": RandomUnderSampler(random_state=42),
        "SMOTEENN": SMOTEENN(random_state=42)
    }

    resampled = {}
    for name, sampler in sampling_techniques.items():
        X_res, y_res = sampler.fit_resample(X, y)
        print(f"\n{name}: {Counter(y_res)}")
        resampled[name] = (X_res, y_res)

    resampled["Original"] = (X, y)
    return resampled

# Sélection de features

def select_top_features(X, y, feature_names, top_k=21):
    """Sélectionne les top features via RandomForest."""
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf.fit(X, y)

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)

    sns.barplot(data=importance.head(top_k), x="importance", y="feature")
    plt.title(f"Top {top_k} Features les plus importantes")
    plt.tight_layout()
    plt.show()

    top_features = importance.head(top_k)["feature"].tolist()
    feature_to_index = {f: i for i, f in enumerate(feature_names)}
    top_indices = [feature_to_index[f] for f in top_features]

    return top_indices, importance
