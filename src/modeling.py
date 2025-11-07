import os
import joblib
import time
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from evaluation import evaluate_model
from xgboost import XGBClassifier
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score,recall_score,f1_score, precision_score,make_scorer
from tensorflow.keras.models import Model,Sequential
from tensorflow.keras.layers import Input, Dense,Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
    
def train_xgboost_models(final_datasets, X_val, y_val):
    """
    Entraîne XGBoost sur les différentes techniques de ré-échantillonnage
    """
    print(" ENTRAÎNEMENT XGBOOST")
    print("="*60)
    
    xgb_models = {}
    xgb_results = {}
    
    for name, (X_resampled, y_resampled) in final_datasets.items():
        print(f"\n--- XGBoost avec {name} ---")
        
        # Configuration XGBoost avec gestion du déséquilibre
        if name == 'Original':
            # Pour les données originales, on utilise scale_pos_weight
            scale_pos_weight = len(y_resampled[y_resampled==0]) / len(y_resampled[y_resampled==1])
            xgb_model = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                eval_metric='logloss'
            )
        else:
            # Pour les données ré-échantillonnées
            xgb_model = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                eval_metric='logloss',
            early_stopping_rounds=20
            )
        
        # Entraînement
        start_time = time.time()
        xgb_model.fit(
            X_resampled, y_resampled,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        training_time = time.time() - start_time
        
        # Prédictions
        y_pred = xgb_model.predict(X_val)
        y_pred_proba = xgb_model.predict_proba(X_val)[:, 1]
        
        # Évaluation
        results = evaluate_model(y_val, y_pred, y_pred_proba, f"XGBoost - {name}")
        results['training_time'] = training_time
        
        xgb_models[name] = xgb_model
        xgb_results[name] = results
        
        print(f"⏱️  Temps d'entraînement: {training_time:.2f}s")
    
    return xgb_models, xgb_results

def train_isolation_forest(X_train, y_train, X_val, y_val):
    """
    Isolation Forest pour la détection d'anomalies
    """
    print("\n ENTRAÎNEMENT ISOLATION FOREST")
    print("="*60)
    
    # Isolation Forest considère les fraudes comme des anomalies (label -1)
    iso_forest = IsolationForest(
        n_estimators=150,
        max_samples='auto',
        contamination=0.001,  # Estimation du taux de fraude
        random_state=42,
        verbose=1
    )
    
    # Entraînement seulement sur les données normales (optionnel)
    # X_train_normal = X_train[y_train == 0]
    
    start_time = time.time()
    iso_forest.fit(X_train)  # On entraîne sur toutes les données
    training_time = time.time() - start_time
    
    # Prédictions (-1 pour anomalies, 1 pour normal)
    y_pred_iso = iso_forest.predict(X_val)
    y_pred_scores = iso_forest.decision_function(X_val)
    
    # Conversion des prédictions: -1 -> 1 (fraude), 1 -> 0 (normal)
    y_pred = (y_pred_iso == -1).astype(int)
    y_pred_proba = -y_pred_scores  # Les scores négatifs indiquent des anomalies
    
    # Normalisation des probabilités entre 0 et 1
    from sklearn.preprocessing import MinMaxScaler
    proba_scaler = MinMaxScaler()
    y_pred_proba = proba_scaler.fit_transform(y_pred_proba.reshape(-1, 1)).flatten()
    
    # Évaluation
    results = evaluate_model(y_val, y_pred, y_pred_proba, "Isolation Forest")
    results['training_time'] = training_time
    
    print(f"  Temps d'entraînement: {training_time:.2f}s")
    
    return iso_forest, results

# AutoEncoder simplifié
def train_autoencoder(X_train, y_train, X_val, y_val):
    
    print("\n ENTRAÎNEMENT AUTOENCODER")
    
    # Construction simplifiée
    input_dim = X_train.shape[1]
    encoding_dim = 8
    
    input_layer = Input(shape=(input_dim,))
    encoder = Dense(128, activation="relu")(input_layer)
    encoder = Dropout(0.2)(encoder)
    encoder = Dense(64, activation="relu")(encoder)
    encoder = Dropout(0.2)(encoder)
    encoder = Dense(32, activation="relu")(encoder)
    encoder = Dropout(0.2)(encoder)
    encoder = Dense(encoding_dim, activation="relu")(encoder)

    encoded = Model(input_layer, encoder, name='encoded')
    
    decoder = Dense(32, activation="relu")(encoder)
    decoder = Dropout(0.2)(decoder)
    decoder = Dense(64, activation="relu")(decoder)
    decoder = Dropout(0.2)(decoder)
    decoder = Dense(128, activation="relu")(decoder)
    decoder = Dropout(0.2)(decoder)
    
    decoder = Dense(input_dim, activation="linear")(decoder)
    
    autoencoder = Model(inputs=input_layer, outputs=decoder)
    
    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    
    # Entraînement sur données normales seulement
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    X_train_normal = X_train[y_train == 0]
    
    history = autoencoder.fit(
        X_train_normal, X_train_normal,
        epochs=50,  # Réduit le nombre d'epochs
        batch_size=64,
        validation_split=0.1,
        verbose=0, # Désactive la progression
        callbacks=[early_stop]
    )
    
    # Calcul des erreurs
    val_reconstructions = autoencoder.predict(X_val, verbose=0)
    val_mse = np.mean(np.power(X_val - val_reconstructions, 2), axis=1)
    
    # Seuil
    train_reconstructions = autoencoder.predict(X_train_normal, verbose=0)
    train_mse = np.mean(np.power(X_train_normal - train_reconstructions, 2), axis=1)
    threshold = np.percentile(train_mse, 95)
    
    # Prédictions
    y_pred = (val_mse > threshold).astype(int)
    y_pred_proba = val_mse / np.max(val_mse)
    
    # Évaluation
    precision = precision_score(y_val, y_pred)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    
    results = {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc_score(y_val, y_pred_proba),
        'threshold': threshold
    }
    
    return autoencoder, results

def compare_models_fixed(xgb_results, iso_results, autoencoder_results):
    
    print("\n" + "="*60)
    print(" COMPARAISON FINALE DES MODÈLES")
    print("="*60)
    
    # Collecte de tous les résultats
    all_results = {}
    
    # Ajout des résultats XGBoost
    for name, results in xgb_results.items():
        all_results[f"XGBoost_{name}"] = results
    
    # Ajout des autres modèles
    all_results["Isolation_Forest"] = iso_results
    all_results["AutoEncoder"] = autoencoder_results
    
    # Création du DataFrame de comparaison (sans training_time)
    comparison_df = pd.DataFrame({
        'Modèle': list(all_results.keys()),
        'Precision': [r['precision'] for r in all_results.values()],
        'Recall': [r['recall'] for r in all_results.values()],
        'F1-Score': [r['f1_score'] for r in all_results.values()],
        'ROC-AUC': [r.get('roc_auc', np.nan) for r in all_results.values()]
    }).sort_values('F1-Score', ascending=False)
    
    print("Tableau de comparaison:")
    print(comparison_df.round(4))
    
    # Visualisation comparative simplifiée
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # F1-Score
    axes[0,0].barh(comparison_df['Modèle'], comparison_df['F1-Score'], color='skyblue')
    axes[0,0].set_title('Comparaison des F1-Scores')
    axes[0,0].set_xlabel('F1-Score')
    
    # Precision vs Recall
    models = comparison_df['Modèle']
    precision = comparison_df['Precision']
    recall = comparison_df['Recall']
    
    x = np.arange(len(models))
    width = 0.35
    
    axes[0,1].bar(x - width/2, precision, width, label='Precision', alpha=0.7)
    axes[0,1].bar(x + width/2, recall, width, label='Recall', alpha=0.7)
    axes[0,1].set_title('Precision vs Recall par Modèle')
    axes[0,1].set_xlabel('Modèles')
    axes[0,1].set_ylabel('Score')
    axes[0,1].set_xticks(x)
    axes[0,1].set_xticklabels(models, rotation=45, ha='right')
    axes[0,1].legend()
    
    # ROC-AUC
    if not comparison_df['ROC-AUC'].isna().all():
        axes[1,0].bar(models, comparison_df['ROC-AUC'], color='lightgreen', alpha=0.7)
        axes[1,0].set_title('Scores ROC-AUC')
        axes[1,0].set_ylabel('ROC-AUC')
        axes[1,0].set_xticks(x)
        axes[1,0].set_xticklabels(models, rotation=45, ha='right')
    
    # Meilleur score par métrique
    best_f1_model = comparison_df.iloc[0]['Modèle']
    best_f1_score = comparison_df.iloc[0]['F1-Score']
    
    axes[1,1].text(0.1, 0.8, f' MEILLEUR MODÈLE:\n{best_f1_model}', 
                  fontsize=12, fontweight='bold', transform=axes[1,1].transAxes)
    axes[1,1].text(0.1, 0.6, f'F1-Score: {best_f1_score:.4f}', 
                  fontsize=10, transform=axes[1,1].transAxes)
    axes[1,1].text(0.1, 0.4, f'Precision: {comparison_df.iloc[0]["Precision"]:.4f}', 
                  fontsize=10, transform=axes[1,1].transAxes)
    axes[1,1].text(0.1, 0.2, f'Recall: {comparison_df.iloc[0]["Recall"]:.4f}', 
                  fontsize=10, transform=axes[1,1].transAxes)
    axes[1,1].set_title('Résumé du Meilleur Modèle')
    axes[1,1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return comparison_df, all_results

def modeling_summary(comparison_df, all_results):
    
    print("="*70)
    print(" MODÉLISATION TERMINÉE - SYNTHÈSE")
    print("="*70)
    
    best_model = comparison_df.iloc[0]
    
    print(f" MEILLEUR MODÈLE : {best_model['Modèle']}")
    print(f" PERFORMANCES :")
    print(f"   • F1-Score: {best_model['F1-Score']:.4f}")
    print(f"   • Precision: {best_model['Precision']:.4f}")
    print(f"   • Recall: {best_model['Recall']:.4f}")
    if not pd.isna(best_model['ROC-AUC']):
        print(f"   • ROC-AUC: {best_model['ROC-AUC']:.4f}")
    
    print(f"\n OBSERVATIONS CLÉS :")
    
    # Analyse des performances par type de modèle
    xgb_models_perf = [r for name, r in all_results.items() if 'XGBoost' in name]
    if xgb_models_perf:
        best_xgb_f1 = max([r['f1_score'] for r in xgb_models_perf])
        print(f"   • Meilleur XGBoost F1: {best_xgb_f1:.4f}")
    
    if 'Isolation_Forest' in all_results:
        print(f"   • Isolation Forest F1: {all_results['Isolation_Forest']['f1_score']:.4f}")
    
    if 'AutoEncoder' in all_results:
        print(f"   • AutoEncoder F1: {all_results['AutoEncoder']['f1_score']:.4f}")
    
    print(f"\n PROCHAINES ÉTAPES :")
    print(f"   1. Analyse SHAP avec le meilleur modèle")
    print(f"   2. Optimisation des hyperparamètres")
    print(f"   3. Évaluation finale sur le test set")
    print("="*70)
    
def save_best_model(final_datasets, X_val, y_val,X_train, y_train):
    
    xgb_models,xgb_results = train_xgboost_models(final_datasets, X_val, y_val)
    iso_forest,result = train_isolation_forest( X_train, y_train,X_val, y_val)
    autoencoder,autoencoder_results = train_autoencoder( X_train, y_train,X_val, y_val)
    comparison_df, all_results = compare_models_fixed(xgb_results, result, autoencoder_results)
    
    # Sélection du meilleur modèle basé sur le F1-Score
    best_model_name = comparison_df.iloc[0]['Modèle']
    best_f1_score = comparison_df.iloc[0]['F1-Score']

    print(f"\n MEILLEUR MODÈLE : {best_model_name}")
    print(f" F1-Score : {best_f1_score:.4f}")

    # Identification du type de modèle et récupération de l'instance
    if 'XGBoost' in best_model_name:
        sampling_technique = best_model_name.replace('XGBoost_', '')
        best_model = xgb_models[sampling_technique]
        model_type = 'XGBoost'
    elif 'Isolation_Forest' in best_model_name:
        best_model = iso_forest
        model_type = 'IsolationForest'
    else:
        best_model = autoencoder
        model_type = 'AutoEncoder'

    print(f" Type de modèle : {model_type}")
    
    
    # Affichage du meilleur modèle
    best_model_name = comparison_df.iloc[0]['Modèle']
    best_f1 = comparison_df.iloc[0]['F1-Score']
    print(f"\n MEILLEUR MODÈLE: {best_model_name}")
    print(f" F1-Score: {best_f1:.4f}")
    
    ae_threshold = autoencoder_results['threshold']

    # Sauvegarde des artefacts de modélisation
    modeling_artifacts = {
        'xgb_models': xgb_models,
        'iso_forest': iso_forest,
        'autoencoder': autoencoder,
        'all_results': all_results,
        'comparison_df': comparison_df,
        'best_model': best_model,
        'best_model_name': best_model_name,
        'ae_threshold': ae_threshold,
        'best_model_name': comparison_df.iloc[0]['Modèle'],
        'best_f1_score' : comparison_df.iloc[0]['F1-Score']
    }
    path = os.path.join('..','models','modeling_artifacts.pkl')
    
    joblib.dump(modeling_artifacts, path)

    print(f" Modèles sauvegardés dans {path}")
    return all_results,comparison_df

def optimizer(model_type,y_train_opt,sampling_tech,X_train_opt,X_val_selected,y_val,xgb_results,iso_results,autoencoder_results):
    
    file_path = Path("..") / 'models' / 'optimized_model.pkl'
    
    if model_type == 'XGBoost':
        logger.info(" OPTIMISATION XGBOOST AVEC RANDOMIZEDSEARCH")
        print("="*50)
        
        # Définition des hyperparamètres à tester
        param_distributions = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 4, 5, 6,8],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'gamma': [0, 0.1, 0.2],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [1, 1.5, 2,2.5]
        }
        
        # Scorer F1 pour l'optimisation
        f1_scorer = make_scorer(f1_score)
        
        # RandomizedSearchCV
        random_search = RandomizedSearchCV(
            estimator=XGBClassifier(
                random_state=42,
                scale_pos_weight=len(y_train_opt[y_train_opt==0]) / len(y_train_opt[y_train_opt==1]) if sampling_tech == 'Original' else 1
            ),
            param_distributions=param_distributions,
            n_iter=20,  # Nombre de combinaisons à tester
            scoring=f1_scorer,
            cv=5,  # Cross-validation à 3 folds
            verbose=1,
            random_state=42,
            n_jobs=-1  # Utiliser tous les cores
        )
        
        print("Début de l'optimisation...")
        start_time = time.time()
        
        # Optimisation
        random_search.fit(X_train_opt, y_train_opt)
        
        optimization_time = time.time() - start_time
        print(f"  Temps d'optimisation: {optimization_time:.2f} secondes")
        
        # Résultats
        print(f"\n MEILLEURS PARAMÈTRES TROUVÉS:")
        best_params = random_search.best_params_
        for param, value in best_params.items():
            print(f"  {param}: {value}")
        
        print(f"\n MEILLEUR SCORE (F1): {random_search.best_score_:.4f}")
        
        # Évaluation sur le set de validation
        best_xgb_model = random_search.best_estimator_
        y_pred_opt = best_xgb_model.predict(X_val_selected)
        y_pred_proba_opt = best_xgb_model.predict_proba(X_val_selected)[:, 1]
        
        # Comparaison avec le modèle original
        original_f1 = xgb_results['f1_score']
        optimized_f1 = f1_score(y_val, y_pred_opt)
        
        print(f"\n COMPARAISON AVANT/APRÈS OPTIMISATION:")
        print(f"  F1-Score original: {original_f1:.4f}")
        print(f"  F1-Score optimisé: {optimized_f1:.4f}")
        print(f"  Amélioration: {optimized_f1 - original_f1:+.4f}")
        
        # Sauvegarde du modèle optimisé
        optimized_models = {
            'best_model': best_xgb_model,
            'best_params': best_params,
            'random_search': random_search,
            'improvement': optimized_f1 - original_f1
        }

        joblib.dump(optimized_models, file_path)
        logger.info(" Modèle XGBoost optimisé sauvegardé")
        
    elif model_type == 'IsolationForest':
        logger.info(" OPTIMISATION ISOLATION FOREST")
        print("="*50)
        
        param_distributions = {
            'n_estimators': [50, 100, 150],
            'max_samples': [0.1, 0.2, 0.5, 'auto'],
            'contamination': [0.001, 0.002, 0.005, 0.01],
            'max_features': [0.5, 0.7, 0.9, 1.0]
        }
        
        f1_scorer = make_scorer(f1_score)
        
        random_search = RandomizedSearchCV(
            estimator=IsolationForest(random_state=42),
            param_distributions=param_distributions,
            n_iter=15,
            scoring=f1_scorer,
            cv=3,
            verbose=1,
            random_state=42,
            n_jobs=-1
        )
        
        print("Début de l'optimisation...")
        start_time = time.time()
        
        # Isolation Forest nécessite une adaptation pour la cross-validation
        from sklearn.base import clone
        
        best_score = -1
        best_params = None
        best_model = None
        
        # Recherche manuelle simplifiée
        for n_estimators in [100, 150]:
            for contamination in [0.001, 0.002, 0.005]:
                for max_samples in [0.1, 0.2]:
                    model = IsolationForest(
                        n_estimators=n_estimators,
                        contamination=contamination,
                        max_samples=max_samples,
                        random_state=42
                    )
                    
                    # Entraînement et évaluation simple
                    model.fit(X_train_opt)
                    y_pred_iso = model.predict(X_val_selected)
                    y_pred = (y_pred_iso == -1).astype(int)
                    current_f1 = f1_score(y_val, y_pred)
                    
                    if current_f1 > best_score:
                        best_score = current_f1
                        best_params = {
                            'n_estimators': n_estimators,
                            'contamination': contamination,
                            'max_samples': max_samples
                        }
                        best_model = clone(model)
        
        optimization_time = time.time() - start_time
        logger.info(f"  Temps d'optimisation: {optimization_time:.2f} secondes")
        
        print(f"\n MEILLEURS PARAMÈTRES TROUVÉS:")
        for param, value in best_params.items():
            print(f"  {param}: {value}")
        
        print(f"\n MEILLEUR SCORE (F1): {best_score:.4f}")
        
        # Comparaison
        original_f1 = iso_results['f1_score']
        print(f"\n COMPARAISON AVANT/APRÈS OPTIMISATION:")
        print(f"  F1-Score original: {original_f1:.4f}")
        print(f"  F1-Score optimisé: {best_score:.4f}")
        print(f"  Amélioration: {best_score - original_f1:+.4f}")
        
        optimized_models = {
            'best_model': best_model,
            'best_params': best_params,
            'improvement': best_score - original_f1
        }
        
        joblib.dump(optimized_models, file_path)
        print(" Modèle Isolation Forest optimisé sauvegardé")
        
        
    else:  # AutoEncoder
        logger.info("OPTIMISATION AUTOENCODER")
        print("="*50)
        
        # Pour AutoEncoder, on optimise l'architecture et les hyperparamètres
        def build_autoencoder_optimized(input_dim, hidden_dim1=32, hidden_dim2=16, hidden_dim3=8, dropout_rate=0.1, learning_rate=0.001):
            autoencoder = Sequential([
                Dense(hidden_dim1, activation='relu', input_shape=(input_dim,)),
                Dropout(dropout_rate),
                Dense(hidden_dim2, activation='relu'),
                Dropout(dropout_rate),
                Dense(hidden_dim3, activation='relu'),
                Dense(hidden_dim2, activation='relu'),
                Dropout(dropout_rate),
                Dense(hidden_dim1, activation='relu'),
                Dropout(dropout_rate),
                Dense(input_dim, activation='linear')
            ])
            
            autoencoder.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse')
            return autoencoder
        
        # Paramètres à tester
        param_combinations = [
            {'hidden_dim1': 128, 'hidden_dim2': 64, 'hidden_dim3': 32, 'dropout_rate': 0.3, 'learning_rate': 0.01},
            {'hidden_dim1': 32, 'hidden_dim2': 16, 'hidden_dim3': 8, 'dropout_rate': 0.1, 'learning_rate': 0.001},
            {'hidden_dim1': 64, 'hidden_dim2': 32, 'hidden_dim3': 16, 'dropout_rate': 0.2, 'learning_rate': 0.001},
            {'hidden_dim1': 32, 'hidden_dim2': 16, 'hidden_dim3': 8, 'dropout_rate': 0.1, 'learning_rate': 0.01},
            {'hidden_dim1': 48, 'hidden_dim2': 24, 'hidden_dim3': 12, 'dropout_rate': 0.15, 'learning_rate': 0.005},
        ]
        
        best_score = -1
        best_params = None
        best_model = None
        
        X_train_normal = X_train_opt[y_train_opt == 0]
        
        print("Début de l'optimisation...")
        start_time = time.time()
        
        for i, params in enumerate(param_combinations):
            print(f"Test combinaison {i+1}/{len(param_combinations)}...")
            
            autoencoder = build_autoencoder_optimized(
                input_dim=X_train_opt.shape[1],
                **params
            )
            
            # Entraînement rapide
            history = autoencoder.fit(
                X_train_normal, X_train_normal,
                epochs=30,
                batch_size=64,
                validation_split=0.1,
                verbose=0
            )
            
            # Évaluation
            val_reconstructions = autoencoder.predict(X_val_selected, verbose=0)
            val_mse = np.mean(np.power(X_val_selected.values - val_reconstructions, 2), axis=1)
            
            # Recherche du meilleur seuil
            train_reconstructions = autoencoder.predict(X_train_normal, verbose=0)
            train_mse = np.mean(np.power(X_train_normal - train_reconstructions, 2), axis=1)
            
            # Test de différents seuils
            for threshold_percentile in [90, 95, 97]:
                threshold = np.percentile(train_mse, threshold_percentile)
                y_pred = (val_mse > threshold).astype(int)
                current_f1 = f1_score(y_val, y_pred)
                
                if current_f1 > best_score:
                    best_score = current_f1
                    best_params = params.copy()
                    best_params['threshold_percentile'] = threshold_percentile
                    best_model = autoencoder
        
        optimization_time = time.time() - start_time
        print(f"  Temps d'optimisation: {optimization_time:.2f} secondes")
        
        print(f"\n MEILLEURS PARAMÈTRES TROUVÉS:")
        for param, value in best_params.items():
            print(f"  {param}: {value}")
        
        print(f"\nMEILLEUR SCORE (F1): {best_score:.4f}")
        
        # Comparaison
        original_f1 = autoencoder_results['f1_score']
        print(f"\n COMPARAISON AVANT/APRÈS OPTIMISATION:")
        print(f"  F1-Score original: {original_f1:.4f}")
        print(f"  F1-Score optimisé: {best_score:.4f}")
        print(f"  Amélioration: {best_score - original_f1:+.4f}")
        
        optimized_models = {
            'best_model': best_model,
            'best_params': best_params,
            'improvement': best_score - original_f1
        }
        
        joblib.dump(optimized_models, 'optimized_autoencoder.pkl')
        print(" AutoEncoder optimisé sauvegardé")