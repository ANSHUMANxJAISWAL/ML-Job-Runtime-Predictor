import numpy as np
import pandas as pd
import joblib
from typing import List, Dict, Any, Tuple
from app.models.schemas import JobInput, PredictionResult
from app.models.registry import model_registry

def format_runtime_human(seconds: float) -> str:
    """
    Formats runtime in seconds to a human-readable string like '4h 23m 12s'.
    """
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(round(seconds % 60))
    
    # Adjust for rounding to 60s
    if s == 60:
        s = 0
        m += 1
    if m == 60:
        m = 0
        h += 1
        
    parts = []
    if h > 0:
        parts.append(f"{h}h")
    if m > 0 or h > 0:
        parts.append(f"{m}m")
    parts.append(f"{s}s")
    
    return " ".join(parts)


class Predictor:
    def __init__(self):
        pass

    def _get_uncertainty_label(self, score: float) -> str:
        if score < 0.12:
            return "Low"
        elif score < 0.28:
            return "Medium"
        else:
            return "High"

    def predict(self, job: JobInput, model_id: str = "default") -> PredictionResult:
        """
        Loads the specified model, preprocesses the job, predicts, 
        and estimates confidence intervals.
        """
        # 1. Load model, preprocessor and metadata
        artifacts = model_registry.load_model(model_id)
        model = artifacts["model"]
        preprocessor = artifacts["preprocessor"]
        metadata = artifacts["metadata"]
        model_type = metadata["type"]
        model_dir = artifacts["model_dir"]
        
        # 2. Structure input to DataFrame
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
        
        # 3. Clean and engineer features to extract raw engineered features (before scaling)
        # This will be returned in the result as feature_values
        cleaned_df = preprocessor.clean_and_impute(df_input, is_training=False)
        from app.data.feature_engineering import engineer_features
        engineered_df, _ = engineer_features(
            cleaned_df, 
            is_training=False, 
            historical_means=preprocessor.historical_means
        )
        
        # 4. Transform features with scaler and encoders
        X_processed = preprocessor.transform(df_input)
        
        # 5. Predict
        if model_type == "baseline":
            pred_seconds = float(model.predict(engineered_df)[0])
            pred_log = np.log1p(pred_seconds)
            
            # For baseline, CIs are heuristically ±25%
            lower_bound = max(1.0, pred_seconds * 0.75)
            upper_bound = pred_seconds * 1.25
            uncertainty_score = 0.25
            std = 0.25 * pred_log
        else:
            pred_log = float(model.predict(X_processed)[0])
            pred_seconds = float(np.expm1(np.clip(pred_log, 0.0, 700.0)))
            
            # Predict bounds
            if model_type in ["random_forest", "ensemble"]:
                # Tree-based variance
                rf_estimator = model if model_type == "random_forest" else model.named_estimators_['rf']
                
                # Predict log runtime with each tree
                tree_preds = [tree.predict(X_processed)[0] for tree in rf_estimator.estimators_]
                std = float(np.std(tree_preds))
                
                lower_log = pred_log - 1.96 * std
                upper_log = pred_log + 1.96 * std
                
                lower_bound = float(np.expm1(lower_log))
                upper_bound = float(np.expm1(upper_log))
                
                # std / mean (log space)
                uncertainty_score = float(std / max(pred_log, 1e-6))
                
            elif model_type in ["xgboost", "lightgbm"] or (model_type == "linear_reg"):
                # Try to load quantile models
                try:
                    q10_model_path = model_dir / "model_q10.joblib"
                    q90_model_path = model_dir / "model_q90.joblib"
                    
                    if q10_model_path.exists() and q90_model_path.exists():
                        q10_model = joblib.load(q10_model_path)
                        q90_model = joblib.load(q90_model_path)
                        
                        lower_log = float(q10_model.predict(X_processed)[0])
                        upper_log = float(q90_model.predict(X_processed)[0])
                        
                        lower_bound = float(np.expm1(lower_log))
                        upper_bound = float(np.expm1(upper_log))
                        
                        # Estimate std deviation from 80% interval width
                        std = float((upper_log - lower_log) / (2.0 * 1.28))
                        uncertainty_score = float(std / max(pred_log, 1e-6))
                    else:
                        raise FileNotFoundError("Quantile models missing.")
                except Exception:
                    # Fallback if quantile models are missing
                    lower_bound = max(1.0, pred_seconds * 0.70)
                    upper_bound = pred_seconds * 1.35
                    std = 0.35 * pred_log
                    uncertainty_score = 0.30
            else:
                # General fallback
                lower_bound = max(1.0, pred_seconds * 0.70)
                upper_bound = pred_seconds * 1.35
                std = 0.35 * pred_log
                uncertainty_score = 0.30
                
        # Make sure bounds are mathematically ordered and >= 1 second
        pred_seconds = max(1.0, pred_seconds) if np.isfinite(pred_seconds) else 1.0
        lower_bound = max(1.0, min(lower_bound, pred_seconds)) if np.isfinite(lower_bound) else 1.0
        upper_bound = max(pred_seconds, upper_bound) if np.isfinite(upper_bound) else pred_seconds
        uncertainty_score = float(np.clip(uncertainty_score, 0.0, 1e6)) if np.isfinite(uncertainty_score) else 1.0
        
        # Format engineered features for JSON serialization
        # (Exclude any numpy data types)
        feature_values_dict = {}
        for col in engineered_df.columns:
            val = engineered_df[col].iloc[0]
            if isinstance(val, (np.integer, np.floating)):
                feature_values_dict[col] = float(val) if isinstance(val, np.floating) else int(val)
            else:
                feature_values_dict[col] = str(val)

        return PredictionResult(
            predicted_runtime_seconds=float(pred_seconds),
            predicted_runtime_human=format_runtime_human(pred_seconds),
            lower_bound_seconds=float(lower_bound),
            upper_bound_seconds=float(upper_bound),
            confidence_level=0.95 if model_type in ["random_forest", "ensemble", "baseline"] else 0.80,
            uncertainty_score=float(uncertainty_score),
            uncertainty_label=self._get_uncertainty_label(uncertainty_score),
            model_used=metadata["name"],
            feature_values=feature_values_dict
        )

    def predict_batch(self, jobs: List[JobInput], model_id: str = "default") -> Dict[str, Any]:
        """
        Runs prediction for a list of job configurations.
        """
        predictions = []
        runtimes = []
        
        for job in jobs:
            res = self.predict(job, model_id=model_id)
            predictions.append(res)
            runtimes.append(res.predicted_runtime_seconds)
            
        runtimes = np.array(runtimes)
        
        # Calculate summary statistics
        summary = {
            "mean_runtime": float(np.mean(runtimes)),
            "median_runtime": float(np.median(runtimes)),
            "total_cluster_time": float(np.sum(runtimes)),
            "p95_runtime": float(np.percentile(runtimes, 95)),
            "mean_runtime_human": format_runtime_human(np.mean(runtimes)),
            "total_cluster_time_human": format_runtime_human(np.sum(runtimes))
        }
        
        return {
            "predictions": predictions,
            "summary": summary
        }

predictor = Predictor()
