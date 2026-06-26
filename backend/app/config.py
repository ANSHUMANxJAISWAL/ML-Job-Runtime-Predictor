import os
from pathlib import Path
from pydantic import BaseModel

class Settings(BaseModel):
    PROJECT_NAME: str = "ML Job Runtime Predictor"
    API_V1_STR: str = "/api/v1"
    
    # Path settings
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    ARTIFACTS_DIR: Path = Path(os.getenv("ARTIFACTS_DIR", str(Path(__file__).resolve().parent.parent.parent / "artifacts")))
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(Path(__file__).resolve().parent.parent.parent / "data")))
    
    DEFAULT_MODEL_ID: str = "ensemble"

settings = Settings()

# Ensure directories exist
settings.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
(settings.ARTIFACTS_DIR / "models").mkdir(parents=True, exist_ok=True)
