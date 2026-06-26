import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, median_absolute_error
from typing import Dict, Any, Tuple, Optional

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes standard regression metrics in the original seconds scale.
    """
    # Clip y_true to prevent division by zero in MAPE
    y_true_clipped = np.maximum(y_true, 1.0)
    
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs(y_true - y_pred) / y_true_clipped) * 100)
    r2 = float(r2_score(y_true, y_pred))
    med_ae = float(median_absolute_error(y_true, y_pred))
    
    # Accuracy thresholds
    ratio = np.abs(y_true - y_pred) / y_true_clipped
    pct_10 = float(np.mean(ratio <= 0.10) * 100)
    pct_25 = float(np.mean(ratio <= 0.25) * 100)
    pct_50 = float(np.mean(ratio <= 0.50) * 100)
    
    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
        "median_absolute_error": med_ae,
        "pct_within_10": pct_10,
        "pct_within_25": pct_25,
        "pct_within_50": pct_50
    }

def analyze_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Bins test predictions by runtime magnitude and calculates RMSE per bin,
    along with basic residual summary stats.
    """
    residuals = y_pred - y_true
    
    # Residual summary statistics
    res_stats = {
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals)),
        "skew": float(np.mean((residuals - np.mean(residuals))**3) / (np.std(residuals)**3 + 1e-6)),
        "min": float(np.min(residuals)),
        "max": float(np.max(residuals))
    }
    
    # Bins by runtime magnitude (in seconds)
    # [0-60s, 1-10min, 10-60min, 1-8hr, 8hr+]
    bins = {
        "0-60s": (0.0, 60.0),
        "1-10min": (60.0, 600.0),
        "10-60min": (600.0, 3600.0),
        "1-8hr": (3600.0, 28800.0),
        "8hr+": (28800.0, float('inf'))
    }
    
    per_bin_rmse = {}
    for bin_name, (low, high) in bins.items():
        indices = np.where((y_true >= low) & (y_true < high))[0]
        if len(indices) > 0:
            bin_rmse = float(np.sqrt(mean_squared_error(y_true[indices], y_pred[indices])))
            per_bin_rmse[bin_name] = bin_rmse
        else:
            per_bin_rmse[bin_name] = 0.0
            
    return per_bin_rmse, res_stats

def evaluate_model(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    baseline_rmse: float,
    job_types: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Consolidates metrics, baseline comparisons, and residual bin analyses.
    """
    metrics = compute_regression_metrics(y_true, y_pred)
    per_bin_rmse, res_stats = analyze_residuals(y_true, y_pred)
    
    # Baseline comparison
    improvement = ((baseline_rmse - metrics["rmse"]) / baseline_rmse) * 100 if baseline_rmse > 0 else 0.0
    
    # Generate scatter plot sample coordinates (up to 500 points)
    np.random.seed(42)
    sample_size = min(500, len(y_true))
    indices = np.random.choice(len(y_true), sample_size, replace=False)
    
    test_residuals_sample = []
    for idx in indices:
        test_residuals_sample.append({
            "actual": float(y_true[idx]),
            "predicted": float(y_pred[idx]),
            "job_type": str(job_types[idx]) if job_types is not None else "batch"
        })
    
    metrics.update({
        "baseline_rmse": baseline_rmse,
        "improvement_over_baseline": float(improvement),
        "per_bin_rmse": per_bin_rmse,
        "residual_stats": res_stats,
        "test_residuals_sample": test_residuals_sample
    })
    
    return metrics

