import joblib
import logging
import pandas as pd
from pathlib import Path
from src.preprocessing import load_data,processed_data
from src.feature_engineering import feature_engineering, prepare_data, resample_datasets, select_top_features
from src.modeling import train_evaluate_model
from src.evaluation import shap_analysis,final_evaluation
from src.modeling import save_best_model,modeling_summary,optimizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

def main():
    df = load_data('data','creditcard.csv')
    
    artifacts = processed_data(df)
    
    file_path = Path("..") / "data" / "preprocessing_artifacts.pkl"

    joblib.dump(artifacts, file_path)
    logger.info(f" Prétraitement complet sauvegardé dans {file_path}")
        
    # Extraire final_datasets
    final_datasets = artifacts['final_datasets']
    X_val_selected = artifacts['X_val']
    y_val = artifacts['y_val']
    top_features = artifacts['top_features'] 
    X_train_scaled = artifacts['X_train']
    y_train = artifacts['y_train']
    feature_importance = artifacts['feature_importance']


    logger.info(" final_datasets chargé avec succès!")
    logger.info(f" Clés disponibles: {list(final_datasets.keys())}")
    
    # Si feature_importance a les indices dans l'index
    top_indices = feature_importance.head(21).index.tolist()

    # Sélection directe par indices
    X_train_special = X_train_scaled[:, top_indices]

    logger.info(f"AutoEncoder - Top {len(top_indices)} features")
    logger.info(f"Train: {X_train_special.shape}, Val: {X_val_selected.shape}")
    
    # Entraînement et sauvegarde du meilleur modèle
    all_results,comparison_df = save_best_model(final_datasets, X_val_selected, y_val, X_train_special, y_train)
    
    # Sythèse des performances
    modeling_summary(comparison_df, all_results)

    iso_results = all_results["Isolation_Forest"]
    autoencoder_results = all_results["AutoEncoder"]
    xgb_results = {k: v for k, v in all_results.items() if 'XGBoost' in k}
    
    artifacts = load_data('data', 'preprocessing_artifacts.pkl')
    
    mod = load_data('models','modeling_artifacts.pkl')
    final = load_data('models','modeling_artifacts_final.pkl')
    analyse = load_data('data','shap_analysis.pkl')
    
    final_datasets = artifacts['final_datasets']
    X_val_selected = artifacts['X_val']
    feature_names = artifacts['top_features']
    y_val = artifacts['y_val']
    X_test_selected = artifacts['X_test']
    y_test = artifacts['y_test']

    # Extraire le meilleur modèle
    best_model = mod['best_model']
    best_model_name = mod['best_model_name']
    xgb_models = mod['xgb_models']
    iso_forest = mod['iso_forest']
    autoencoder = mod['autoencoder']
    results = mod['all_results']

    best_f1 = final['best_f1_score']
    
    shap_artifacts = analyse
    explainer = shap_artifacts['explainer']

    logger.info(" Importation Réussie!")
    
    
        
    # Identification du meilleur modèle
    logger.info(" Récupération du meilleur modèle et préparation pour l'analyse shap...")

    try:

        logger.info(f"Meilleur modèle identifié: {best_model_name}")

        if 'XGBoost' in best_model_name:
            # Extraire la technique de sampling du nom
            sampling_tech = best_model_name.replace('XGBoost_', '')
            model_to_optimize = xgb_models[sampling_tech]
            X_train_opt, y_train_opt = final_datasets[sampling_tech]
            model_type = 'XGBoost'
            print(f"Type: XGBoost avec {sampling_tech}")
            
        elif 'Isolation_Forest' in best_model_name:
            best_model = iso_forest
            model_type = 'IsolationForest'
            X_train_opt, y_train_opt = X_train_scaled[top_features], y_train
            print("Type: Isolation Forest")
            
        else:
            best_model = autoencoder
            model_type = 'AutoEncoder'
            X_train_opt, y_train_opt = X_train_scaled[top_features], y_train
            print("Type: AutoEncoder")
    except Exception as e:
        logger.error(f" Erreur lors de l'identification du meilleur modèle: {e}")
        
    print(f"Type de modèle à optimiser: {model_type}")
    print(f"Données d'entraînement: {X_train_opt.shape}")
    
    logger.info(" Début de l'analyse shap...")
    shap_analysis(X_val_selected,feature_names,best_model,best_model_name,best_f1,model_type,y_val)
    
    # Résumé des insights
    print("\n" + "="*60)
    print(" SYNTHÈSE DES RÉSULTATS")
    print("="*60)

    print(f"MEILLEUR MODÈLE: {best_model_name}")
    print(f"F1-SCORE: {best_f1:.4f}")

    if model_type == 'XGBoost' and 'shap_artifacts' in locals():
        print(f"\n TOP 5 FEATURES (SHAP):")
        top_features = shap_artifacts['feature_importance'].head(5)
        for i, (feature, importance) in enumerate(top_features.items()):
            print(f"  {i+1}. {feature}: {importance:.4f}")
            
        print(f"\n EXPECTED VALUE: {explainer.expected_value:.4f}")
        
    print("\n💡 RECOMMANDATIONS:")
    print("• Les features avec haute importance SHAP sont critiques")
    print("• Valeurs SHAP positives → suspicion de fraude") 
    print("• Valeurs SHAP négatives → transaction normale")
    print("="*60)

    
    logger.info(" Analyse SHAP terminée.")
    logger.info(" Début de l'optimisation du modèle...")

    optimizer(model_type,y_train_opt,sampling_tech,X_train_opt,X_val_selected,y_val,xgb_results[sampling_tech],iso_results,autoencoder_results)
    logger.info(" Optimisation terminée.")
    
    # Chargement du modèle optimisé selon le type
    if model_type == 'XGBoost':
        optimized_artifacts = load_data('models','optimized_xgb_model.pkl')
        optimized_model = optimized_artifacts['best_model']
    elif model_type == 'IsolationForest':
        optimized_artifacts = load_data('models','optimized_iso_model.pkl')
        optimized_model = optimized_artifacts['best_model']
    else:
        optimized_artifacts = load_data('models','optimized_autoencoder.pkl')
        optimized_model = optimized_artifacts['best_model']

    logger.info(f" Modèle {model_type} optimisé chargé")
    logger.info(f" Amélioration du F1-Score: {optimized_artifacts['improvement']:+.4f}")

    final_evaluation(X_test_selected,y_test,optimized_model,model_type,optimized_artifacts,X_train_opt,y_train_opt,iso_results,autoencoder_results,xgb_results,best_model_name,sampling_tech)