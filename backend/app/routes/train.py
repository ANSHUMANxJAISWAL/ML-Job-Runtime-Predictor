from fastapi import APIRouter, BackgroundTasks, HTTPException
import numpy as np
from app.models.schemas import TrainRequest, TrainStatusResponse
from app.background.training_job import create_training_job, run_training_async, get_job_status

router = APIRouter()

@router.post("/train")
def train_model(request: TrainRequest, background_tasks: BackgroundTasks):
    """
    Launches model training asynchronously.
    """
    allowed_types = ["baseline", "linear_reg", "random_forest", "xgboost", "lightgbm", "ensemble"]
    if request.model_type not in allowed_types:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid model_type. Must be one of {allowed_types}"
        )
    if request.dataset_mode not in {"synthetic", "real"}:
        raise HTTPException(status_code=400, detail="dataset_mode must be 'synthetic' or 'real'.")
        
    try:
        job_id = create_training_job()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    
    # Estimate time remaining based on model selection and HPO flag
    est_minutes = 1
    if request.model_type in ["xgboost", "ensemble"]:
        if request.run_hpo:
            est_minutes = int(np.ceil(request.hpo_trials * 3 / 60)) or 1
        else:
            est_minutes = 2
    elif request.model_type == "random_forest":
        est_minutes = 2
        
    # Queue execution
    background_tasks.add_task(
        run_training_async,
        job_id=job_id,
        model_type=request.model_type,
        run_hpo=request.run_hpo,
        hpo_trials=request.hpo_trials,
        dataset_mode=request.dataset_mode
    )
    
    return {
        "job_id": job_id,
        "status": "started",
        "estimated_minutes": int(est_minutes)
    }

@router.get("/train/status/{job_id}", response_model=TrainStatusResponse)
def get_train_status(job_id: str):
    """
    Polls the status of an active or completed training job.
    """
    status_info = get_job_status(job_id)
    if not status_info:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return status_info
