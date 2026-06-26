import time
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, Callable, List
from datetime import datetime
import joblib

# ML imports
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.model_selection import KFold, cross_val_score
import xgboost as xgb
import lightgbm as lgb

from app.config import settings
from app.data.loader import load_dataset
from app.data.preprocessor import prepare_datasets, DataPreprocessor
from app.models.registry import model_registry, MedianGroupModel
from app.training.evaluator import evaluate_model
from app.training.hyperparameter import optimize_xgboost

def train_and_register_model(
    model_type: str = "ensemble",
    run_hpo: bool = False,
    hpo_trials: int = 50,
    dataset_mode: str = "synthetic",
    status_callback: Optional[Callable[[int, str, Optional[Dict[str, Any]]], None]] = None
) -> Dict[str, Any]:
    """
    Orchestrates the entire training pipeline: data loading, preprocessing,
    hyperparameter tuning, model training, cross-validation, evaluation,
    SHAP caching, and registry persistence.
    """
    def update_status(progress: int, step: str, metrics: Optional[Dict[str, Any]] = None):
        if status_callback:
            status_callback(progress, step, metrics)
        print(f"[{progress}%] {step}")

    # 1. Load data
    update_status(5, "Loading data...")
    df = load_dataset(mode=dataset_mode)
    dataset_size = len(df)
    
    # 2. Preprocessing & Splitting
    update_status(15, "Engineering features and preprocessing...")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_datasets(df)
    
    # 3. Fit Baseline Model to establish baseline_rmse
    update_status(25, "Fitting heuristic baseline...")
    # Baseline expects raw/unscaled columns in dataframe
    # We will split dataframe in same index to get test y
    baseline_model = MedianGroupModel()
    # Fit using original df. We map job_type and priority_tier
    # We can reconstruct dataframe from original indices or just fit on df
    # Let's align it with indices. We split by stratified train_test_split.
    # To keep baseline fitting identical, we pass the original df slice.
    # We will do this by passing a df of training features.
    
    # Reconstruct train/test DataFrames for Baseline model
    # It is easier to fit Baseline on training dataframe, then predict on test dataframe
    # Let's map indexes
    def get_stratify_col(d):
        def map_priority_tier(p):
            if p <= 2: return "critical"
            elif p <= 5: return "high"
            elif p <= 8: return "normal"
            else: return "best_effort"
        return d['priority'].apply(map_priority_tier)
        
    df_split = df.copy()
    df_split['priority_tier'] = get_stratify_col(df_split)
    df_split['stratify_col'] = df_split['priority_tier']
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(
        df_split, test_size=0.2, random_state=42, stratify=df_split['stratify_col']
    )
    
    baseline_model.fit(train_df, train_df['actual_runtime'].values)
    baseline_preds = baseline_model.predict(test_df)
    baseline_rmse = float(np.sqrt(np.mean((test_df['actual_runtime'].values - baseline_preds) ** 2)))
    
    update_status(30, f"Baseline RMSE: {baseline_rmse:.2f} seconds")

    # 4. Optional Hyperparameter Optimization (Optuna) for XGBoost
    best_params = {}
    if model_type in ["xgboost", "ensemble"] and run_hpo:
        update_status(35, f"Running Optuna HPO for XGBoost ({hpo_trials} trials)...")
        def optuna_cb(trial_num, val_rmse, params):
            # Report progress during HPO
            current_progress = 35 + int((trial_num / hpo_trials) * 20)
            update_status(current_progress, f"Running HPO (trial {trial_num}/{hpo_trials}, CV RMSE: {val_rmse:.4f})...")
            
        best_params, _, _ = optimize_xgboost(
            X_train, y_train, 
            n_trials=hpo_trials, 
            n_jobs=-1,
            callback=optuna_cb
        )
        update_status(55, f"HPO complete. Best params found.")

    # 5. Model initialization
    update_status(60, f"Initializing {model_type} model...")
    
    # Default model parameters
    rf_params = {
        "n_estimators": 50, 
        "max_depth": None, 
        "min_samples_leaf": 5, 
        "n_jobs": 1, 
        "random_state": 42,
        "oob_score": False
    }
    
    xgb_params = {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 1
    }
    # Override with HPO params if available
    if best_params:
        xgb_params.update(best_params)
        
    lgb_params = {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": 1,
        "verbosity": -1
    }

    # Instantiation
    if model_type == "baseline":
        model = MedianGroupModel()
    elif model_type == "linear_reg":
        # Linear Regression with degree 2 polynomial features on continuous elements
        model = Pipeline([
            ('poly', PolynomialFeatures(degree=2, include_bias=False)),
            ('lr', LinearRegression())
        ])
    elif model_type == "random_forest":
        model = RandomForestRegressor(**rf_params)
    elif model_type == "xgboost":
        model = xgb.XGBRegressor(**xgb_params)
    elif model_type == "lightgbm":
        model = lgb.LGBMRegressor(**lgb_params)
    elif model_type == "ensemble":
        # Base models for stacking
        rf_base = RandomForestRegressor(**rf_params)
        xgb_base = xgb.XGBRegressor(**xgb_params)
        lgb_base = lgb.LGBMRegressor(**lgb_params)
        
        # Meta-learner is Ridge
        model = StackingRegressor(
            estimators=[
                ('rf', rf_base),
                ('xgb', xgb_base),
                ('lgb', lgb_base)
            ],
            final_estimator=Ridge(alpha=1.0),
            cv=5,
            n_jobs=1
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # 6. Fit and evaluate the model
    start_time = time.time()
    update_status(70, f"Training {model_type} model on training set...")
    
    # Fits on X_train, y_train (y is in log space: log_runtime)
    if model_type == "baseline":
        # Baseline model needs job_type and priority_tier from original df
        model.fit(train_df, train_df['actual_runtime'].values)
    else:
        model.fit(X_train, y_train)
        
    training_time = time.time() - start_time
    
    # Cross validation scores
    cv_mean = None
    cv_std = None
    if model_type not in ["baseline", "linear_reg", "ensemble"]:
        update_status(75, "Performing 5-fold cross-validation...")
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1)
        cv_mean = float(-np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))
    
    # 7. Predict on test set and evaluate
    update_status(80, "Evaluating model on test set...")
    if model_type == "baseline":
        # Baseline model returns actual scale predictions
        preds_seconds = model.predict(test_df)
    else:
        preds_log = model.predict(X_test)
        # Inverse log transform target: expm1(log_runtime)
        preds_seconds = np.expm1(preds_log)
        
    y_test_seconds = np.expm1(y_test)
    metrics = evaluate_model(
        y_test_seconds, 
        preds_seconds, 
        baseline_rmse, 
        job_types=test_df['job_type'].values
    )

    
    metrics.update({
        "training_time_seconds": training_time,
        "cv_scores_mean": cv_mean,
        "cv_scores_std": cv_std
    })

    # 8. Train Quantile Models (if XGBoost or LightGBM or Stacking Ensemble) for Confidence Intervals
    extra_artifacts = {}
    if model_type in ["xgboost", "ensemble"]:
        update_status(85, "Training quantile regression models for confidence intervals...")
        # Train quantile 0.1 model
        xgb_q10 = xgb.XGBRegressor(
            **xgb_params,
            objective="reg:quantileerror",
            quantile_alpha=0.1
        )
        xgb_q10.fit(X_train, y_train)
        extra_artifacts["model_q10"] = xgb_q10
        
        # Train quantile 0.9 model
        xgb_q90 = xgb.XGBRegressor(
            **xgb_params,
            objective="reg:quantileerror",
            quantile_alpha=0.9
        )
        xgb_q90.fit(X_train, y_train)
        extra_artifacts["model_q90"] = xgb_q90

    # 9. Pre-compute/Cache Global SHAP values (expensive)
    # We will import explainer here and compute SHAP on 500 samples
    update_status(90, "Computing SHAP values for explainability...")
    shap_global = None
    if model_type not in ["baseline", "linear_reg"]:
        try:
            from app.inference.explainer import compute_global_shap
            # Pick a subset of 500 samples
            np.random.seed(42)
            subset_indices = np.random.choice(len(X_test), min(500, len(X_test)), replace=False)
            X_shap = X_test[subset_indices]
            
            # Extract tree model if ensemble
            if model_type == "ensemble":
                # Use the fitted XGBoost base estimator for SHAP TreeExplainer
                tree_model = model.named_estimators_['xgb']
            else:
                tree_model = model
                
            shap_global = compute_global_shap(tree_model, X_shap, feature_names)
        except Exception as e:
            print(f"Error computing global SHAP: {e}")
            shap_global = {"feature_importances": [], "interaction_effects": []}

    # 10. Save model and metadata to registry
    update_status(95, "Saving artifacts to model registry...")
    name_map = {
        "baseline": "Heuristic Median Baseline",
        "linear_reg": "Polynomial Linear Regression",
        "random_forest": "Random Forest Regressor",
        "xgboost": "XGBoost Regressor",
        "lightgbm": "LightGBM Regressor",
        "ensemble": "Stacking Ensemble (RF, XGB, LGBM)"
    }
    
    metadata = model_registry.save_model(
        model_id=model_type,
        name=name_map.get(model_type, model_type),
        model_type=model_type,
        model=model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        metrics=metrics,
        dataset_size=dataset_size,
        shap_global=shap_global,
        extra_artifacts=extra_artifacts
    )
    
    update_status(100, f"Training complete. Model saved as '{model_type}'.", metrics)
    return metadata
