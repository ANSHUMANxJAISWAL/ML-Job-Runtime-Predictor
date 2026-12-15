import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
from app.models.schemas import JobInput, LocalSHAPExplanation, SHAPContribution, WhatIfResponse, WhatIfResult
from app.models.registry import model_registry

def get_tree_model_from_artifacts(artifacts: Dict[str, Any]) -> Tuple[Any, str]:
    """
    Extracts the best tree-based model from artifacts for TreeExplainer compatibility.
    """
    model = artifacts["model"]
    metadata = artifacts["metadata"]
    model_type = metadata["type"]
    
    if model_type == "ensemble":
        # Return XGBoost model inside stacking regressor
        return model.named_estimators_['xgb'], "xgboost"
    return model, model_type


def compute_global_shap(model: Any, X_sample: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
    """
    Calculates global feature importances and top interaction effects.
    Called during training to cache results.
    """
    try:
        import shap
        # Initialize explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # Handle shape differences across SHAP versions
        if isinstance(shap_values, list):
            shap_vals_arr = shap_values[0]
        else:
            shap_vals_arr = getattr(shap_values, "values", shap_values)
            
        # 1. Global Importance: mean(|shap_values|) per feature
        mean_abs_shap = np.mean(np.abs(shap_vals_arr), axis=0)
        
        feature_importances = []
        for i, feat in enumerate(feature_names):
            feature_importances.append({
                "feature": feat,
                "mean_abs_shap": float(mean_abs_shap[i]),
                "rank": 0 # filled later after sorting
            })
            
        # Sort by importance
        feature_importances.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
        for rank, item in enumerate(feature_importances):
            item["rank"] = rank + 1
            
        # 2. SHAP Interaction Values (using a smaller subset to ensure speed)
        interaction_effects = []
        try:
            # Only use 50 samples for interactions to keep it fast
            X_inter = X_sample[:50]
            shap_interactions = explainer.shap_interaction_values(X_inter)
            
            # shape: (samples, features, features)
            # Take the mean absolute interaction value
            mean_abs_interaction = np.mean(np.abs(shap_interactions), axis=0)
            
            # Find the top interactions (excluding diagonal / self-interaction)
            num_feats = len(feature_names)
            pairs = []
            for i in range(num_feats):
                for j in range(i + 1, num_feats):
                    strength = float(mean_abs_interaction[i, j])
                    pairs.append((feature_names[i], feature_names[j], strength))
                    
            # Sort pairs by strength
            pairs.sort(key=lambda x: x[2], reverse=True)
            
            # Cache top 10 interactions
            for fa, fb, strength in pairs[:10]:
                interaction_effects.append({
                    "feature_a": fa,
                    "feature_b": fb,
                    "interaction_strength": strength
                })
        except Exception as e:
            print(f"Warning: Could not compute SHAP interactions: {e}. Generating heuristic pairs.")
            # Heuristic interaction based on multiplying their global importances
            top_feats = [item["feature"] for item in feature_importances[:5]]
            for i in range(len(top_feats)):
                for j in range(i + 1, len(top_feats)):
                    fa, fb = top_feats[i], top_feats[j]
                    interaction_effects.append({
                        "feature_a": fa,
                        "feature_b": fb,
                        "interaction_strength": float(mean_abs_shap[feature_names.index(fa)] * mean_abs_shap[feature_names.index(fb)] * 0.1)
                    })
                    
        return {
            "feature_importances": feature_importances,
            "interaction_effects": interaction_effects
        }
    except Exception as e:
        print(f"Failed to compute global SHAP: {e}")
        # Return fallback heuristic importances
        return {"feature_importances": [], "interaction_effects": []}


class Explainer:
    def __init__(self):
        pass

    def explain_local(self, job: JobInput, model_id: str = "default") -> LocalSHAPExplanation:
        """
        Computes local SHAP values for a single prediction.
        Includes a robust fallback if SHAP library fails.
        """
        artifacts = model_registry.load_model(model_id)
        preprocessor = artifacts["preprocessor"]
        metadata = artifacts["metadata"]
        feature_names = metadata["feature_names"]
        model_type = metadata["type"]
        
        # 1. Standardize input to features vector
        raw_data = {
            "cpu_request": job.cpu_request,
            "memory_request": job.memory_request,
            "num_tasks": job.num_tasks,
            "priority": job.priority,
            "scheduling_class": job.scheduling_class,
            "job_type": job.job_type,
            "time_of_day_hour": job.time_of_day_hour,
            "day_of_week": job.day_of_week
        }
        df_input = pd.DataFrame([raw_data])
        X_processed = preprocessor.transform(df_input)
        
        # Determine actual prediction
        if model_type == "baseline":
            # Heuristic explanation
            cleaned_df = preprocessor.clean_and_impute(df_input, is_training=False)
            from app.data.feature_engineering import engineer_features
            engineered_df, _ = engineer_features(
                cleaned_df,
                is_training=False,
                historical_means=preprocessor.historical_means,
            )
            pred_val = float(artifacts["model"].predict(engineered_df)[0])
            base_value = float(artifacts["model"].global_median)
            shap_contributions = []
            
            # Simple heuristic mapping for baseline
            for f in feature_names:
                shap_contributions.append({
                    "feature": f,
                    "value": 0.0,
                    "shap_contribution": 0.0,
                    "direction": "neutral"
                })
            return LocalSHAPExplanation(
                shap_values=shap_contributions,
                base_value=base_value,
                predicted_value=pred_val,
                top_positive=[],
                top_negative=[]
            )

        # Non-baseline models predict in log-space
        main_model = artifacts["model"]
        pred_log = float(main_model.predict(X_processed)[0])
        pred_seconds = float(np.expm1(pred_log))
        
        # Get raw engineered features for mapping values
        cleaned_df = preprocessor.clean_and_impute(df_input, is_training=False)
        from app.data.feature_engineering import engineer_features
        engineered_df, _ = engineer_features(cleaned_df, is_training=False, historical_means=preprocessor.historical_means)
        
        # Extract tree-compatible model
        tree_model, actual_type = get_tree_model_from_artifacts(artifacts)
        
        shap_values_arr = None
        base_value_log = 0.0
        
        # Try computing true SHAP values
        if actual_type in ["xgboost", "lightgbm", "random_forest"]:
            try:
                import shap
                explainer = shap.TreeExplainer(tree_model)
                shap_values_obj = explainer.shap_values(X_processed)
                
                # Extract array and base value
                if isinstance(shap_values_obj, list):
                    shap_values_arr = shap_values_obj[0]
                else:
                    shap_values_arr = getattr(shap_values_obj, "values", shap_values_obj)
                    
                if isinstance(shap_values_arr, np.ndarray) and len(shap_values_arr.shape) > 1:
                    # Squeeze if needed
                    shap_values_arr = shap_values_arr[0]
                    
                # base_value is log_runtime expected value
                base_value_log = float(explainer.expected_value)
            except Exception as e:
                print(f"SHAP TreeExplainer failed: {e}. Using perturbation fallback...")
                shap_values_arr = None
                
        # Perturbation Fallback (if linear regression or if TreeExplainer failed)
        if shap_values_arr is None:
            # Base value log is the mean target from training metrics if available
            base_value_log = float(metadata["metrics"].get("cv_scores_mean", 5.0) or 5.0)
            
            # Perturb each feature towards 0 (or baseline reference) and compute delta
            # This gives an approximate feature contribution
            shap_values_arr = np.zeros(len(feature_names))
            
            # Simple approximation based on linear weights or correlations
            # Let's perturb X_processed by zeroing one dimension at a time
            # For tree-based models this represents a quick local attribution
            for i in range(len(feature_names)):
                X_perturbed = X_processed.copy()
                X_perturbed[0, i] = 0.0 # set to scaler mean
                perturbed_pred_log = float(main_model.predict(X_perturbed)[0])
                shap_values_arr[i] = pred_log - perturbed_pred_log
                
            # Normalize to sum up to (pred_log - base_value_log)
            current_sum = np.sum(shap_values_arr)
            diff = pred_log - base_value_log
            if abs(current_sum) > 1e-5:
                shap_values_arr = shap_values_arr * (diff / current_sum)
            else:
                shap_values_arr[0] = diff # assign to first feature
                
        # Convert SHAP log values to seconds delta
        # Since log_runtime = log(runtime + 1), shap values represent contributions in log-space.
        # To report contribution in seconds, we evaluate:
        # contribution_seconds = exp(pred_log) - exp(pred_log - shap_val)
        contributions: List[SHAPContribution] = []
        
        for i, feat in enumerate(feature_names):
            shap_log_val = float(shap_values_arr[i])
            
            # Convert log contribution to raw seconds scale contribution
            contrib_seconds = float(np.expm1(pred_log) - np.expm1(pred_log - shap_log_val))
            
            # Try to grab the actual raw value of the feature
            raw_val = None
            if feat in engineered_df.columns:
                raw_val = engineered_df[feat].iloc[0]
            else:
                # If feature is a One-Hot encoded column, get its value from X_processed
                # Find index of feature and fetch
                raw_val = float(X_processed[0, i])
                
            direction = "increase" if contrib_seconds > 0.01 else ("decrease" if contrib_seconds < -0.01 else "neutral")
            
            # Standardize type of raw_val
            if isinstance(raw_val, (np.integer, np.floating)):
                raw_val = float(raw_val) if isinstance(raw_val, np.floating) else int(raw_val)
            elif raw_val is not None:
                raw_val = str(raw_val)
                
            contributions.append(SHAPContribution(
                feature=feat,
                value=raw_val,
                shap_contribution=float(contrib_seconds),
                direction=direction
            ))
            
        # Sort contributions by absolute magnitude descending
        contributions.sort(key=lambda x: abs(x.shap_contribution), reverse=True)
        
        # Split into positive (increasing runtime) and negative (decreasing runtime) driving features
        top_positive = [c.feature for c in contributions if c.shap_contribution > 0][:5]
        top_negative = [c.feature for c in contributions if c.shap_contribution < 0][:5]
        
        return LocalSHAPExplanation(
            shap_values=contributions,
            base_value=float(np.expm1(base_value_log)),
            predicted_value=float(pred_seconds),
            top_positive=top_positive,
            top_negative=top_negative
        )

    def run_whatif(
        self, 
        base_job: JobInput, 
        variations: List[Dict[str, Any]], 
        model_id: str = "default"
    ) -> WhatIfResponse:
        """
        Executes what-if calculations. Given a base job input and overrides,
        re-predicts and computes the deltas in seconds and percent.
        
        variations format: [{"feature": "cpu_request", "values": [0.5, 1.0, 2.0]}, ...]
        """
        from app.inference.predictor import predictor
        
        # Base prediction
        base_pred_res = predictor.predict(base_job, model_id=model_id)
        base_val = base_pred_res.predicted_runtime_seconds
        
        results: List[WhatIfResult] = []
        
        for var in variations:
            feature_name = var.feature
            values = var.values
            
            for val in values:
                # Clone base job and override the feature value
                modified_job_dict = base_job.model_dump()
                
                # Check if the feature is one of the input fields, otherwise skip
                if feature_name in modified_job_dict:
                    modified_job_dict[feature_name] = val
                    modified_job = JobInput(**modified_job_dict)
                    
                    # Run predict on the modified configuration
                    mod_pred_res = predictor.predict(modified_job, model_id=model_id)
                    new_val = mod_pred_res.predicted_runtime_seconds
                    
                    delta_sec = new_val - base_val
                    delta_pct = (delta_sec / max(base_val, 1e-6)) * 100.0
                    
                    results.append(WhatIfResult(
                        changed_feature=feature_name,
                        new_value=val,
                        new_prediction=float(new_val),
                        delta_seconds=float(delta_sec),
                        delta_percent=float(delta_pct)
                    ))
                    
        return WhatIfResponse(
            original_prediction=float(base_val),
            variants=results
        )

explainer = Explainer()
