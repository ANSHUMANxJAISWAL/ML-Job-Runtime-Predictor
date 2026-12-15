from fastapi import APIRouter, HTTPException, Query
from pydantic import ValidationError
from app.models.schemas import JobInput, LocalSHAPExplanation, GlobalSHAPExplanation, WhatIfRequest, WhatIfResponse
from app.inference.explainer import explainer
from app.models.registry import model_registry

router = APIRouter()

@router.post("/explain", response_model=LocalSHAPExplanation)
def explain_local_prediction(job: JobInput):
    """
    Computes local SHAP attributions explaining why a prediction was made.
    """
    try:
        explanation = explainer.explain_local(job, model_id=job.model_id)
        return explanation
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Local explanation error: {str(e)}")

@router.get("/explain/global", response_model=GlobalSHAPExplanation)
def get_global_explanations(model_id: str = "default"):
    """
    Retrieves pre-computed cached global SHAP importances and interaction effects.
    """
    try:
        artifacts = model_registry.load_model(model_id)
        shap_global = artifacts.get("shap_global")
        
        if not shap_global or not shap_global.get("feature_importances"):
            # Return empty structure or calculate on the fly
            # We will return cached data structure
            meta = artifacts["metadata"]
            feature_names = meta.get("feature_names", [])
            # Mock if not computed
            importances = []
            for i, feat in enumerate(feature_names):
                importances.append({
                    "feature": feat,
                    "mean_abs_shap": 0.0,
                    "rank": i + 1
                })
            shap_global = {
                "feature_importances": importances,
                "interaction_effects": []
            }
            
        return shap_global
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/explain/whatif", response_model=WhatIfResponse)
def explain_whatif(request: WhatIfRequest, model_id: str = Query("default")):
    """
    Runs real-time prediction updates over a slider/range of override parameters.
    """
    try:
        response = explainer.run_whatif(
            base_job=request.base_job,
            variations=request.variations,
            model_id=model_id
        )
        return response
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors(include_url=False)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"What-If evaluation error: {str(e)}")
