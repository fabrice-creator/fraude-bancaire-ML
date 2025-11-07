import joblib
import logging
import pandas as pd
from pathlib import Path
from feature_engineering import feature_engineering, prepare_data, resample_datasets, select_top_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Chargement des données
def load_data(folder_path: str, file: str) -> pd.DataFrame:

    """Charge un fichier CSV depuis un dossier."""
    file_path = Path("..") / folder_path / file
    
    if not file_path.exists():
        logger.error(f" Fichier introuvable : {file_path}")
        raise FileNotFoundError(f" Fichier introuvable : {file_path}")

    ext = file_path.suffix.lower()
    try:
        if ext == ".csv":
            logger.info(f" Chargement CSV : {file_path}")
            return pd.read_csv(file_path)

        elif ext == ".pkl":
            logger.info(f" Chargement PKL : {file_path}")
            with open(file_path, "rb") as f:
                return joblib.load(f)

        elif ext in [".xls", ".xlsx"]:
            logger.info(f" Chargement Excel : {file_path}")
            return pd.read_excel(file_path)

        else:
            logger.warning(f" Format de fichier non supporté : {ext}")
            raise ValueError(f" Format de fichier non supporté : {ext}")
    except Exception as e:
        logger.error(f" Erreur lors du chargement du fichier : {e}")
        raise

def processed_data(df):
    
    df = feature_engineering(df)
    
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names, preprocessor = prepare_data(df)
    resampled_data = resample_datasets(X_train, y_train)

    top_indices, importance = select_top_features(X_train, y_train, feature_names)
    final_datasets = {k: (X[:, top_indices], y) for k, (X, y) in resampled_data.items()}

    artifacts = {
        "final_datasets": final_datasets,
        "X_val": X_val[:, top_indices],
        "X_test": X_test[:, top_indices],
        "y_val": y_val,
        "y_test": y_test,
        "top_features": [feature_names[i] for i in top_indices],
        "feature_importance": importance,
        "preprocessor": preprocessor
    }

    return artifacts