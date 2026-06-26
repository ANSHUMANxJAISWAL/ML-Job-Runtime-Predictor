from fastapi import APIRouter, HTTPException
from app.models.schemas import JobInput, PredictionResult, BatchRequest, BatchResponse
from app.inference.predictor import predictor

router = APIRouter()

@router.post("/predict", response_model=PredictionResult)
def predict_job(job: JobInput):
    """
    Predicts the runtime for a single machine learning job configuration.
    """
    try:
        result = predictor.predict(job, model_id=job.model_id)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest):
    """
    Predicts the runtime for multiple machine learning job configurations (up to 500).
    """
    if len(request.jobs) > 500:
        raise HTTPException(status_code=400, detail="Batch size limits exceeded. Max 500 records allowed.")
    if not request.jobs:
        raise HTTPException(status_code=400, detail="Empty job list.")
        
    try:
        results = predictor.predict_batch(request.jobs, model_id=request.model_id)
        return BatchResponse(
            predictions=results["predictions"],
            summary=results["summary"]
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")
