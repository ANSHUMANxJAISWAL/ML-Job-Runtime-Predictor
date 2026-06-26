import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple

def engineer_features(
    df: pd.DataFrame, 
    is_training: bool = True, 
    historical_means: Optional[Dict[str, float]] = None
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Transforms raw features into 15+ engineered features.
    
    Returns:
        DataFrame with engineered features.
        Dictionary of historical job_type means (computed if is_training=True, otherwise passed in).
    """
    out_df = df.copy()
    
    # 1. log_cpu_request
    out_df['log_cpu_request'] = np.log1p(out_df['cpu_request'])
    
    # 2. log_memory_request
    out_df['log_memory_request'] = np.log1p(out_df['memory_request'])
    
    # 3. cpu_memory_ratio
    out_df['cpu_memory_ratio'] = out_df['cpu_request'] / (out_df['memory_request'] + 1e-6)
    
    # 4. resource_intensity
    out_df['resource_intensity'] = out_df['cpu_request'] * out_df['memory_request']
    
    # 5. cpu_efficiency_class
    # Use bins that cover the full potential range of cpu_request [0.001, 96]
    out_df['cpu_efficiency_class'] = pd.cut(
        out_df['cpu_request'], 
        bins=[-0.1, 0.1, 0.5, 2.0, 200.0], 
        labels=["minimal", "light", "medium", "heavy"]
    ).astype(str)
    
    # 6. log_num_tasks
    out_df['log_num_tasks'] = np.log1p(out_df['num_tasks'])
    
    # 7. task_complexity_score
    out_df['task_complexity_score'] = (
        out_df['num_tasks'] * out_df['cpu_request'] * 0.5 + 
        out_df['memory_request'] * 0.3
    )
    
    # 8. is_large_job
    out_df['is_large_job'] = (out_df['num_tasks'] > 100).astype(int)
    
    # 9. is_high_memory
    out_df['is_high_memory'] = (out_df['memory_request'] > 10.0).astype(int)
    
    # 10. priority_tier
    def map_priority_tier(p):
        if p <= 2:
            return "critical"
        elif p <= 5:
            return "high"
        elif p <= 8:
            return "normal"
        else:
            return "best_effort"
            
    # Priority can be scalar or pandas Series
    if isinstance(out_df['priority'], pd.Series):
        out_df['priority_tier'] = out_df['priority'].apply(map_priority_tier)
    else:
        out_df['priority_tier'] = map_priority_tier(out_df['priority'])
        
    # 11. is_preemptible
    out_df['is_preemptible'] = out_df['scheduling_class'].isin([0, 1]).astype(int)
    
    # 12. priority_resource_interaction
    out_df['priority_resource_interaction'] = out_df['priority'] * out_df['log_cpu_request']
    
    # 13. is_business_hours
    out_df['is_business_hours'] = (
        (out_df['time_of_day_hour'] >= 9) & (out_df['time_of_day_hour'] <= 18)
    ).astype(int)
    
    # 14. is_weekend
    out_df['is_weekend'] = (out_df['day_of_week'] >= 5).astype(int)
    
    # 15. hour_sin & hour_cos (cyclical encoding)
    out_df['hour_sin'] = np.sin(2 * np.pi * out_df['time_of_day_hour'] / 24.0)
    out_df['hour_cos'] = np.cos(2 * np.pi * out_df['time_of_day_hour'] / 24.0)
    
    # 16. rolling_avg_runtime_by_jobtype
    res_historical_means = {}
    if is_training:
        if 'actual_runtime' in out_df.columns:
            # Shift by 1 inside group to prevent data leakage, then backfill
            rolling = out_df.groupby('job_type')['actual_runtime'].transform(
                lambda x: x.rolling(100, min_periods=1).mean().shift(1)
            )
            global_means = out_df.groupby('job_type')['actual_runtime'].mean().to_dict()
            res_historical_means = {str(k): float(v) for k, v in global_means.items()}
            
            # Fill NaNs with the corresponding job_type's global mean
            for jt, gm in global_means.items():
                rolling.loc[(out_df['job_type'] == jt) & (rolling.isna())] = gm
                
            out_df['rolling_avg_runtime_by_jobtype'] = rolling.fillna(300.0)
        else:
            # Fallback if actual_runtime is not present
            out_df['rolling_avg_runtime_by_jobtype'] = 300.0
    else:
        # At inference, use cached global means mapping
        if historical_means:
            # If job_type is a Series, map it. If it is a scalar, use it directly.
            if isinstance(out_df['job_type'], pd.Series):
                mapped = out_df['job_type'].map(historical_means)
                out_df['rolling_avg_runtime_by_jobtype'] = mapped.fillna(300.0)
            else:
                out_df['rolling_avg_runtime_by_jobtype'] = historical_means.get(
                    str(out_df['job_type']), 300.0
                )
        else:
            out_df['rolling_avg_runtime_by_jobtype'] = 300.0
            
    return out_df, res_historical_means
