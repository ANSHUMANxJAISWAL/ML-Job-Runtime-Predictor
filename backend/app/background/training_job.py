import uuid
import threading
from typing import Dict, Any, Optional
from app.training.trainer import train_and_register_model

# Global registry of background jobs
# key: job_id (str) -> value: Dict[str, Any]
training_jobs: Dict[str, Dict[str, Any]] = {}
lock = threading.Lock()

def create_training_job() -> str:
    """
    Creates a new training job slot and returns the UUID.
    """
    job_id = str(uuid.uuid4())
    with lock:
        if any(job["status"] in {"started", "running"} for job in training_jobs.values()):
            raise RuntimeError("A training job is already running. Wait for it to finish before starting another.")
        training_jobs[job_id] = {
            "job_id": job_id,
            "status": "started",
            "progress_percent": 0,
            "current_step": "Queued",
            "metrics": None,
            "error": None
        }
    return job_id


def run_training_async(
    job_id: str,
    model_type: str,
    run_hpo: bool,
    hpo_trials: int,
    dataset_mode: str
):
    """
    Asynchronous training worker. Updates progress metrics inside the global registry.
    """
    def progress_callback(progress: int, step: str, metrics: Optional[Dict[str, Any]] = None):
        with lock:
            if job_id in training_jobs:
                training_jobs[job_id]["progress_percent"] = progress
                training_jobs[job_id]["current_step"] = step
                if metrics:
                    training_jobs[job_id]["metrics"] = metrics
                    
    with lock:
        if job_id in training_jobs:
            training_jobs[job_id]["status"] = "running"
            training_jobs[job_id]["current_step"] = "Initializing..."
            
    try:
        # Run trainer
        metadata = train_and_register_model(
            model_type=model_type,
            run_hpo=run_hpo,
            hpo_trials=hpo_trials,
            dataset_mode=dataset_mode,
            status_callback=progress_callback
        )
        
        with lock:
            if job_id in training_jobs:
                training_jobs[job_id]["status"] = "completed"
                training_jobs[job_id]["progress_percent"] = 100
                training_jobs[job_id]["current_step"] = "Finished"
                # Store core metrics
                training_jobs[job_id]["metrics"] = metadata.get("metrics")
                
    except Exception as e:
        import traceback
        err_msg = f"Training failed: {str(e)}\n{traceback.format_exc()}"
        print(err_msg)
        with lock:
            if job_id in training_jobs:
                training_jobs[job_id]["status"] = "failed"
                training_jobs[job_id]["current_step"] = "Error"
                training_jobs[job_id]["error"] = str(e)


def get_job_status(job_id: str) -> Optional[Dict[str, Any]]:
    """
    Queries current job status.
    """
    with lock:
        return training_jobs.get(job_id)
