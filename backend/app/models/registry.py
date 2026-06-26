import os
import json
import joblib
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from app.config import settings

class MedianGroupModel:
    """
    Heuristic baseline model that predicts the median runtime 
    based on job_type and priority_tier.
    """
    def __init__(self):
        self.medians = {}
        self.global_median = 300.0

    def fit(self, X, y):
        # X is a DataFrame with 'job_type' and 'priority_tier' columns
        import pandas as pd
        df = pd.DataFrame(X)
        df['target'] = y
        
        # Calculate group medians
        grouped = df.groupby(['job_type', 'priority_tier'])['target'].median()
        self.medians = {f"{k[0]}|{k[1]}": float(v) for k, v in grouped.items()}
        self.global_median = float(np.median(y))
        return self

    def predict(self, X):
        import pandas as pd
        df = pd.DataFrame(X)
        preds = []
        for _, row in df.iterrows():
            key = f"{row['job_type']}|{row['priority_tier']}"
            preds.append(self.medians.get(key, self.global_median))
        return np.array(preds)


class ModelRegistry:
    def __init__(self, registry_dir: Path = settings.ARTIFACTS_DIR / "models"):
        self.registry_dir = registry_dir
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._init_registry_file()

    def _init_registry_file(self):
        self.registry_file = self.registry_dir / "registry.json"
        if not self.registry_file.exists():
            with open(self.registry_file, "w") as f:
                json.dump({"default_model": settings.DEFAULT_MODEL_ID, "models": {}}, f, indent=4)

    def _read_registry_data(self) -> Dict[str, Any]:
        self._init_registry_file()
        try:
            with open(self.registry_file, "r") as f:
                return json.load(f)
        except Exception:
            return {"default_model": settings.DEFAULT_MODEL_ID, "models": {}}

    def _write_registry_data(self, data: Dict[str, Any]):
        with open(self.registry_file, "w") as f:
            json.dump(data, f, indent=4)

    def save_model(
        self,
        model_id: str,
        name: str,
        model_type: str,
        model: Any,
        preprocessor: Any,
        feature_names: List[str],
        metrics: Dict[str, Any],
        dataset_size: int,
        shap_global: Optional[Dict[str, Any]] = None,
        extra_artifacts: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Saves a trained model and its preprocessor, metrics, and global SHAP data.
        """
        model_folder = self.registry_dir / model_id
        model_folder.mkdir(parents=True, exist_ok=True)

        # Save artifacts
        model_path = model_folder / "model.joblib"
        preprocessor_path = model_folder / "preprocessor.joblib"
        
        joblib.dump(model, model_path)
        joblib.dump(preprocessor, preprocessor_path)

        if shap_global:
            with open(model_folder / "shap_global.json", "w") as f:
                json.dump(shap_global, f, indent=4)

        if extra_artifacts:
            for art_name, art_val in extra_artifacts.items():
                if isinstance(art_val, (dict, list)):
                    with open(model_folder / f"{art_name}.json", "w") as f:
                        json.dump(art_val, f, indent=4)
                else:
                    joblib.dump(art_val, model_folder / f"{art_name}.joblib")

        # Create metadata
        metadata = {
            "id": model_id,
            "name": name,
            "type": model_type,
            "trained_at": datetime.utcnow().isoformat() + "Z",
            "dataset_size": dataset_size,
            "metrics": metrics,
            "feature_names": feature_names
        }

        with open(model_folder / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

        # Update central registry index
        reg_data = self._read_registry_data()
        reg_data["models"][model_id] = {
            "id": model_id,
            "name": name,
            "type": model_type,
            "trained_at": metadata["trained_at"],
            "dataset_size": dataset_size,
            "metrics": metrics
        }
        
        # If there's no default model yet or we set default to ensemble, assign
        if not reg_data.get("default_model") or reg_data["default_model"] == "default":
            reg_data["default_model"] = model_id
            
        self._write_registry_data(reg_data)
        return metadata

    def load_model(self, model_id: str) -> Dict[str, Any]:
        """
        Loads the model, preprocessor, and metadata.
        """
        reg_data = self._read_registry_data()
        if model_id == "default":
            model_id = reg_data.get("default_model", settings.DEFAULT_MODEL_ID)

        model_folder = self.registry_dir / model_id
        if not model_folder.exists() or not (model_folder / "metadata.json").exists():
            # If not exists, check if any models are registered, otherwise raise FileNotFoundError
            models = self.list_models()
            if models:
                model_id = models[0]["id"]
                model_folder = self.registry_dir / model_id
            else:
                raise FileNotFoundError(f"Model ID '{model_id}' not found in registry.")

        model = joblib.load(model_folder / "model.joblib")
        preprocessor = joblib.load(model_folder / "preprocessor.joblib")
        
        with open(model_folder / "metadata.json", "r") as f:
            metadata = json.load(f)

        shap_global = None
        shap_file = model_folder / "shap_global.json"
        if shap_file.exists():
            with open(shap_file, "r") as f:
                shap_global = json.load(f)

        return {
            "model": model,
            "preprocessor": preprocessor,
            "metadata": metadata,
            "shap_global": shap_global,
            "model_dir": model_folder
        }

    def list_models(self) -> List[Dict[str, Any]]:
        """
        Returns all registered models.
        """
        reg_data = self._read_registry_data()
        models = []
        for m_id, m_info in reg_data["models"].items():
            model_folder = self.registry_dir / m_id
            if (model_folder / "metadata.json").exists():
                is_default = (m_id == reg_data.get("default_model"))
                m_info["is_default"] = is_default
                models.append(m_info)
        # Sort by trained_at desc
        models.sort(key=lambda x: x["trained_at"], reverse=True)
        return models

    def get_model_metadata(self, model_id: str) -> Optional[Dict[str, Any]]:
        reg_data = self._read_registry_data()
        if model_id == "default":
            model_id = reg_data.get("default_model", settings.DEFAULT_MODEL_ID)
            
        model_folder = self.registry_dir / model_id
        meta_file = model_folder / "metadata.json"
        if meta_file.exists():
            with open(meta_file, "r") as f:
                meta = json.load(f)
                meta["is_default"] = (model_id == reg_data.get("default_model"))
                return meta
        return None

    def set_default_model(self, model_id: str):
        reg_data = self._read_registry_data()
        if model_id not in reg_data["models"]:
            model_folder = self.registry_dir / model_id
            if not model_folder.exists():
                raise KeyError(f"Model {model_id} does not exist.")
            # Put in dict if folder exists
            with open(model_folder / "metadata.json", "r") as f:
                meta = json.load(f)
            reg_data["models"][model_id] = {
                "id": model_id,
                "name": meta["name"],
                "type": meta["type"],
                "trained_at": meta["trained_at"],
                "dataset_size": meta["dataset_size"],
                "metrics": meta["metrics"]
            }
        reg_data["default_model"] = model_id
        self._write_registry_data(reg_data)

    def get_default_model_id(self) -> str:
        reg_data = self._read_registry_data()
        return reg_data.get("default_model", settings.DEFAULT_MODEL_ID)

model_registry = ModelRegistry()
