import time
import json
import optuna
import numpy as np
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from typing import Dict, Any, Tuple, Callable, Optional, List

def optimize_xgboost(
    X: np.ndarray, 
    y: np.ndarray, 
    n_trials: int = 50, 
    n_jobs: int = -1,
    callback: Optional[Callable[[int, float, Dict[str, Any]], None]] = None
) -> Tuple[Dict[str, Any], optuna.Study, List[Dict[str, Any]]]:
    """
    Runs Optuna HPO to optimize XGBoost hyperparameters on log-transformed target.
    
    Returns:
        best_params: Dictionary of best parameters
        study: The Optuna Study object
        optimization_history: List of trial dictionaries
    """
    # Use smaller sample or CV splits if dataset is huge to avoid long delays in demo
    # We will use 5-fold CV as requested, but if dataset size > 10000, we can subset for HPO.
    if len(X) > 10000:
        # Stratified or simple subsetting
        indices = np.random.choice(len(X), 10000, replace=False)
        X_hpo = X[indices]
        y_hpo = y[indices]
    else:
        X_hpo = X
        y_hpo = y
        
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "random_state": 42,
            "n_jobs": n_jobs,
            "verbosity": 0
        }
        
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_hpo)):
            X_tr, X_val = X_hpo[train_idx], X_hpo[val_idx]
            y_tr, y_val = y_hpo[train_idx], y_hpo[val_idx]
            
            model = xgb.XGBRegressor(**params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            cv_scores.append(rmse)
            
            # Report intermediate values for pruning
            trial.report(rmse, fold)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
                
        mean_rmse = float(np.mean(cv_scores))
        
        if callback:
            callback(trial.number, mean_rmse, params)
            
        return mean_rmse

    # Configure study and optuna logging
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", 
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    )
    
    study.optimize(objective, n_trials=n_trials)
    
    # Compile optimization history
    optimization_history = []
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            optimization_history.append({
                "trial_number": t.number,
                "value": t.value,
                "params": t.params,
                "datetime": t.datetime_start.isoformat() if t.datetime_start else ""
            })
            
    return study.best_params, study, optimization_history
