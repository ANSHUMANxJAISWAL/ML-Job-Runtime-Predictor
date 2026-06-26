from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any
from app.models.registry import model_registry

router = APIRouter()

@router.get("/models", response_model=List[Dict[str, Any]])
def list_models():
    """
    Returns a list of all trained and registered models.
    """
    return model_registry.list_models()

@router.get("/models/{model_id}/metrics")
def get_model_metrics(model_id: str):
    """
    Retrieves full evaluation metrics, residual analysis, CV scores, 
    and feature importances for a specific model.
    """
    meta = model_registry.get_model_metadata(model_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' metrics not found.")
        
    metrics = meta.get("metrics", {})
    
    # Extract feature importance from model internals if missing in metrics
    # In tree models, we can retrieve feature importances
    feature_importances = metrics.get("feature_importances")
    if not feature_importances:
        try:
            artifacts = model_registry.load_model(model_id)
            model = artifacts["model"]
            feature_names = meta.get("feature_names", [])
            model_type = meta.get("type")
            
            importances_dict = {}
            if model_type == "random_forest":
                importances = model.feature_importances_
                importances_dict = {f: float(v) for f, v in zip(feature_names, importances)}
            elif model_type == "xgboost":
                importances = model.feature_importances_
                importances_dict = {f: float(v) for f, v in zip(feature_names, importances)}
            elif model_type == "lightgbm":
                importances = model.feature_importances_
                importances_dict = {f: float(v) for f, v in zip(feature_names, importances)}
            elif model_type == "ensemble":
                # Average base models' importances
                xgb_imp = model.named_estimators_['xgb'].feature_importances_
                rf_imp = model.named_estimators_['rf'].feature_importances_
                lgb_imp = model.named_estimators_['lgb'].feature_importances_
                avg_imp = (xgb_imp + rf_imp + lgb_imp) / 3.0
                importances_dict = {f: float(v) for f, v in zip(feature_names, avg_imp)}
            elif model_type == "linear_reg":
                # Use coefficients
                try:
                    coefs = model.named_steps['lr'].coef_
                    # Take absolute sum of polynomial coefficients mapped back, 
                    # or simply mock feature names coefficients
                    # For simplicity, we can grab coefficients
                    # Since polynomial features expands size, we map the first N elements
                    for i, f in enumerate(feature_names):
                        if i < len(coefs):
                            importances_dict[f] = float(abs(coefs[i]))
                except Exception:
                    importances_dict = {f: 0.0 for f in feature_names}
            else:
                importances_dict = {f: 0.0 for f in feature_names}
                
            metrics["feature_importances"] = importances_dict
        except Exception as e:
            print(f"Could not compute feature importances: {e}")
            metrics["feature_importances"] = {f: 0.0 for f in meta.get("feature_names", [])}
            
    return {
        "model_id": model_id,
        "name": meta["name"],
        "type": meta["type"],
        "trained_at": meta["trained_at"],
        "dataset_size": meta["dataset_size"],
        "metrics": metrics,
        "feature_names": meta.get("feature_names", [])
    }

@router.post("/models/{model_id}/set-default")
def set_default_model(model_id: str):
    """
    Sets the active default model used when model_id='default' in prediction.
    """
    try:
        model_registry.set_default_model(model_id)
        return {"status": "success", "message": f"Default model set to '{model_id}'."}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
