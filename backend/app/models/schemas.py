from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict

class JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cpu_request: float = Field(..., ge=0.001, le=96.0, description="CPU cores requested (0.001 to 96)")
    memory_request: float = Field(..., ge=0.001, le=512.0, description="Memory requested in GB (0.001 to 512)")
    num_tasks: int = Field(..., ge=1, le=10000, description="Number of tasks in the job (1 to 10000)")
    priority: int = Field(..., ge=0, le=11, description="Scheduling priority (0 to 11)")
    scheduling_class: int = Field(..., ge=0, le=3, description="Scheduling class (0 to 3)")
    job_type: str = Field(..., pattern="^(batch|service|production)$", description="Job type: 'batch', 'service', or 'production'")
    time_of_day_hour: int = Field(..., ge=0, le=23, description="Hour of submission (0 to 23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0 to 6, 0=Monday)")
    model_id: str = Field("default", description="Model ID to use for prediction")

class PredictionResult(BaseModel):
    predicted_runtime_seconds: float
    predicted_runtime_human: str
    lower_bound_seconds: float
    upper_bound_seconds: float
    confidence_level: float
    uncertainty_score: float
    uncertainty_label: str
    model_used: str
    feature_values: Dict[str, Any]

class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    jobs: List[JobInput] = Field(..., min_length=1, max_length=500)
    model_id: str = "default"

class BatchResponse(BaseModel):
    predictions: List[PredictionResult]
    summary: Dict[str, Any]

class ModelListItem(BaseModel):
    id: str
    name: str
    type: str
    trained_at: str
    dataset_size: int
    metrics: Dict[str, Any]
    is_default: bool

class ModelMetrics(BaseModel):
    rmse: float
    mae: float
    mape: float
    r2: float
    median_absolute_error: float
    pct_within_10: float
    pct_within_25: float
    pct_within_50: float
    baseline_rmse: float
    improvement_over_baseline: float
    training_time_seconds: float
    cv_scores_mean: Optional[float] = None
    cv_scores_std: Optional[float] = None
    per_bin_rmse: Dict[str, float]
    feature_importances: Dict[str, float]
    residual_stats: Dict[str, float]

class TrainRequest(BaseModel):
    model_type: str = Field("ensemble", description="Model types: baseline, linear_reg, random_forest, xgboost, lightgbm, ensemble")
    run_hpo: bool = Field(False, description="Whether to run Optuna Hyperparameter Optimization")
    hpo_trials: int = Field(10, ge=1, le=20, description="Number of HPO trials (limited to 20)")
    dataset_mode: str = Field("synthetic", description="Dataset source: synthetic or real")

class TrainStatusResponse(BaseModel):
    job_id: str
    status: str
    progress_percent: int
    current_step: str
    metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class SHAPContribution(BaseModel):
    feature: str
    value: Any
    shap_contribution: float
    direction: str

class LocalSHAPExplanation(BaseModel):
    shap_values: List[SHAPContribution]
    base_value: float
    predicted_value: float
    top_positive: List[str]
    top_negative: List[str]

class GlobalSHAPImportance(BaseModel):
    feature: str
    mean_abs_shap: float
    rank: int

class GlobalSHAPInteraction(BaseModel):
    feature_a: str
    feature_b: str
    interaction_strength: float

class GlobalSHAPExplanation(BaseModel):
    feature_importances: List[GlobalSHAPImportance]
    interaction_effects: List[GlobalSHAPInteraction]

class WhatIfVariation(BaseModel):
    feature: Literal[
        "cpu_request", "memory_request", "num_tasks", "priority",
        "scheduling_class", "job_type", "time_of_day_hour", "day_of_week"
    ]
    values: List[Any] = Field(..., min_length=1, max_length=50)

class WhatIfResult(BaseModel):
    changed_feature: str
    new_value: Any
    new_prediction: float
    delta_seconds: float
    delta_percent: float

class WhatIfResponse(BaseModel):
    original_prediction: float
    variants: List[WhatIfResult]

class WhatIfRequest(BaseModel):
    base_job: JobInput
    variations: List[WhatIfVariation] = Field(..., min_length=1, max_length=8)
