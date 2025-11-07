import shap
import logging
import joblib
import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix,roc_auc_score,make_scorer,auc,recall_score,precision_recall_curve,average_precision_score,f1_score, precision_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

def evaluate_model(y_true, y_pred, y_pred_proba=None, model_name=""):
    """
    Évaluation complète d'un modèle de classification
    """
    print(f"\n{'='*50}")
    print(f" ÉVALUATION - {model_name}")
    print(f"{'='*50}")
    
    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    
    # Métriques principales
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"Matrice de confusion:")
    print(cm)
    print(f"\n Métriques détaillées:")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    
    if y_pred_proba is not None:
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)
        print(f"ROC-AUC   : {roc_auc:.4f}")
        print(f"Avg Precision : {avg_precision:.4f}")
    
    # Rapport de classification détaillé
    print(f"\n Rapport de classification:")
    print(classification_report(y_true, y_pred, target_names=['Non-Fraude', 'Fraude']))
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc if y_pred_proba is not None else None,
        'avg_precision': avg_precision if y_pred_proba is not None else None,
        'confusion_matrix': cm
    }
    
def shap_analysis(X_val_selected,best_model,model_type):
    """
    Analyse SHAP pour l'interprétabilité du modèle
    """
    print("===== LANCEMENT DE L'ANALYSE SHAP ================================================================================")

    # Analyse SHAP seulement si c'est XGBoost
    if model_type == 'XGBoost':
        print(" LANCEMENT DE L'ANALYSE SHAP")
        
        
        # Préparation des données
        X_val_for_shap = X_val_selected
        
        # Échantillonnage pour performance
        sample_size = min(500, len(X_val_for_shap))
        X_sample = X_val_for_shap.sample(sample_size, random_state=42)
        
        print(f" Calcul SHAP sur {sample_size} échantillons...")
        
        # Explainers SHAP
        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(X_sample)
        
        print("✅ SHAP calculé avec succès")
        
        # 1. Summary Plot
        print("\n 1. Importance globale des features")
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.title("SHAP Summary Plot - Importance des Features")
        plt.tight_layout()
        plt.show()
        
        # 2. Bar Plot
        print(" 2. Importance moyenne (bar plot)")
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
        plt.title("SHAP Feature Importance")
        plt.tight_layout()
        plt.show()
        
        # 3. Dependence Plots pour les top features
        print(" 3. Dependence plots des features importantes")
        
        # Calcul de l'importance
        shap_df = pd.DataFrame(shap_values, columns=X_sample.columns)
        feature_importance = shap_df.abs().mean().sort_values(ascending=False)
        top_features = feature_importance.head(2).index.tolist()  # Juste 2 pour éviter trop de plots
        
        for feature in top_features:
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(feature, shap_values, X_sample, show=False)
            plt.title(f"SHAP Dependence Plot - {feature}")
            plt.tight_layout()
            plt.show()
        
        # Sauvegarde des résultats SHAP
        shap_artifacts = {
            'explainer': explainer,
            'shap_values': shap_values,
            'X_sample': X_sample,
            'feature_importance': feature_importance
        }
        shap_path = Path("..") / 'data' / 'shap_analysis.pkl'
        joblib.dump(shap_artifacts, shap_path)
        print(" Analyse SHAP sauvegardée")
        
    else:
        logger.info(f" SHAP n'est pas optimal pour {model_type}")
        print("Se concentrer sur l'importance des features natives")
        
        if hasattr(best_model, 'feature_importances_'):
            print("\n Importance des features (méthode native):")
            feature_imp = pd.DataFrame({
                'feature': X_val_selected.columns,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(feature_imp.head(10))
            
            plt.figure(figsize=(10, 6))
            sns.barplot(data=feature_imp.head(10), x='importance', y='feature')
            plt.title('Top 10 Features les Plus Importantes')
            plt.tight_layout()
            plt.show()
    
    
def final_evaluation(X_test_selected,y_test,optimized_model,model_type,optimized_artifacts,X_train_opt,y_train_opt,iso_results,autoencoder_results,xgb_results,best_model_name,sampling_tech):
    
    logger.info(" ÉVALUATION FINALE SUR LE TEST SET")
    print("="*50)

    print(f"Test set: {X_test_selected.shape}")

    # Évaluation selon le type de modèle
    if model_type == 'XGBoost':
        # Prédictions
        y_test_pred = optimized_model.predict(X_test_selected)
        y_test_proba = optimized_model.predict_proba(X_test_selected)[:, 1]
        
    elif model_type == 'IsolationForest':
        # Prédictions Isolation Forest
        y_test_pred_iso = optimized_model.predict(X_test_selected)
        y_test_pred = (y_test_pred_iso == -1).astype(int)
        y_test_scores = optimized_model.decision_function(X_test_selected)
        y_test_proba = -y_test_scores
        # Normalisation
        
        proba_scaler = MinMaxScaler()
        y_test_proba = proba_scaler.fit_transform(y_test_proba.reshape(-1, 1)).flatten()
        
    else:  # AutoEncoder
        # Prédictions AutoEncoder
        test_reconstructions = optimized_model.predict(X_test_selected.values, verbose=0)
        test_mse = np.mean(np.power(X_test_selected.values - test_reconstructions, 2), axis=1)
        
        # Calcul du seuil optimal sur les données d'entraînement
        X_train_normal = X_train_opt[y_train_opt == 0]
        train_reconstructions = optimized_model.predict(X_train_normal, verbose=0)
        train_mse = np.mean(np.power(X_train_normal - train_reconstructions, 2), axis=1)
        threshold = np.percentile(train_mse, optimized_artifacts['best_params']['threshold_percentile'])
        
        y_test_pred = (test_mse > threshold).astype(int)
        y_test_proba = test_mse / np.max(test_mse)

    # Métriques finales
    test_precision = precision_score(y_test, y_test_pred)
    test_recall = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)
    test_roc_auc = roc_auc_score(y_test, y_test_proba)

    print(" PERFORMANCES SUR LE TEST SET:")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall:    {test_recall:.4f}")
    print(f"F1-Score:  {test_f1:.4f}")
    print(f"ROC-AUC:   {test_roc_auc:.4f}")

    # Matrice de confusion
    

    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Non-Fraude', 'Fraude'])
    disp.plot(cmap='Blues')
    plt.title('Matrice de Confusion - Test Set')
    plt.show()

    # Rapport de classification détaillé
    print("\n RAPPORT DE CLASSIFICATION DÉTAILLÉ:")
    print(classification_report(y_test, y_test_pred, target_names=['Non-Fraude', 'Fraude']))
    
    # Comparaison finale avant/après optimisation
    print("\n" + "="*60)
    print(" COMPARAISON FINALE: AVANT vs APRÈS OPTIMISATION")
    print("="*60)

    # Performance originale sur validation
    if model_type == 'XGBoost':
        original_perf = xgb_results[sampling_tech]
    elif model_type == 'IsolationForest':
        original_perf = iso_results
    else:
        original_perf = autoencoder_results

    print(" ÉVOLUTION DES PERFORMANCES:")
    print(f"{'Métrique':<12} {'Avant':<8} {'Après':<8} {'Amélioration':<12}")
    print("-" * 45)
    print(f"{'Precision':<12} {original_perf['precision']:.4f}   {test_precision:.4f}   {test_precision - original_perf['precision']:+.4f}")
    print(f"{'Recall':<12} {original_perf['recall']:.4f}   {test_recall:.4f}   {test_recall - original_perf['recall']:+.4f}")
    print(f"{'F1-Score':<12} {original_perf['f1_score']:.4f}   {test_f1:.4f}   {test_f1 - original_perf['f1_score']:+.4f}")

    # Sauvegarde des résultats finaux
    final_results = {
        'model_type': model_type,
        'best_model_name': best_model_name,
        'optimized_model': optimized_model,
        'test_performance': {
            'precision': test_precision,
            'recall': test_recall,
            'f1_score': test_f1,
            'roc_auc': test_roc_auc
        },
        'improvement_vs_original': {
            'precision': test_precision - original_perf['precision'],
            'recall': test_recall - original_perf['recall'],
            'f1_score': test_f1 - original_perf['f1_score']
        },
        'best_params': optimized_artifacts.get('best_params', {})
    }
    path = Path("..") / 'models' / 'final_optimized_model.pkl'
    joblib.dump(final_results, path)
    logger.info(" Résultats finaux sauvegardés")