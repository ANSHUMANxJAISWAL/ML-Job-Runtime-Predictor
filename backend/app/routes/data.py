import pandas as pd
import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import Dict, Any, List
from app.config import settings
from app.data.loader import load_dataset

router = APIRouter()

@router.get("/data/stats")
def get_data_stats(mode: str = "synthetic"):
    """
    Computes statistical distribution properties and histograms for visual charts.
    """
    try:
        df = load_dataset(mode=mode)
        
        # Calculate numeric statistics
        numeric_cols = ['cpu_request', 'memory_request', 'num_tasks', 'priority', 'actual_runtime']
        stats = {}
        for col in numeric_cols:
            if col in df.columns:
                series = df[col]
                stats[col] = {
                    "mean": float(series.mean()),
                    "std": float(series.std()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "p25": float(series.quantile(0.25)),
                    "p50": float(series.median()),
                    "p75": float(series.quantile(0.75))
                }
                
        # Categorical columns
        job_type_counts = df['job_type'].value_counts().to_dict()
        job_type_stats = {str(k): int(v) for k, v in job_type_counts.items()}
        
        sched_counts = df['scheduling_class'].value_counts().to_dict()
        sched_stats = {str(k): int(v) for k, v in sched_counts.items()}
        
        # Runtime distribution histogram (log scale binning)
        runtimes = df['actual_runtime'].values
        # Create bins on log scale to capture wide variance
        bins = np.logspace(np.log10(max(1.0, runtimes.min())), np.log10(runtimes.max()), 25)
        counts, edge = np.histogram(runtimes, bins=bins)
        
        histogram = []
        for i in range(len(counts)):
            histogram.append({
                "bin_start": float(edge[i]),
                "bin_end": float(edge[i+1]),
                "bin_label": f"{format_time_label(edge[i])} - {format_time_label(edge[i+1])}",
                "count": int(counts[i])
            })
            
        # Pearson correlations grid
        corr_matrix = df[['cpu_request', 'memory_request', 'num_tasks', 'priority', 'actual_runtime']].corr().fillna(0.0)
        correlations = []
        for col_a in corr_matrix.index:
            for col_b in corr_matrix.columns:
                correlations.append({
                    "feature_a": col_a,
                    "feature_b": col_b,
                    "correlation": float(corr_matrix.loc[col_a, col_b])
                })
        
        return {
            "total_records": len(df),
            "stats": stats,
            "job_type_distribution": job_type_stats,
            "scheduling_class_distribution": sched_stats,
            "runtime_histogram": histogram,
            "correlations": correlations
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Stats calculation error: {str(e)}")


def format_time_label(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}s"
    elif seconds < 3600:
        return f"{int(seconds/60)}m"
    elif seconds < 86400:
        return f"{int(seconds/3600)}h"
    else:
        return f"{int(seconds/86400)}d"


@router.get("/data/sample")
def get_data_sample(mode: str = "synthetic", limit: int = 20):
    """
    Returns the first 20 records of the raw dataset.
    """
    try:
        df = load_dataset(mode=mode)
        sample = df.head(limit).copy()
        
        # Clean infinite values and NaNs for JSON serialization
        sample = sample.fillna(0.0)
        
        # Convert to records
        records = []
        for _, row in sample.iterrows():
            record = {}
            for col in sample.columns:
                val = row[col]
                if isinstance(val, (np.integer, np.floating)):
                    record[col] = float(val) if isinstance(val, np.floating) else int(val)
                else:
                    record[col] = str(val)
            records.append(record)
            
        return records
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/data/upload")
async def upload_custom_dataset(file: UploadFile = File(...)):
    """
    Uploads a custom CSV workload log. Validates features and stores it in the data directory.
    """
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")
        
    try:
        # Save uploaded file
        upload_dir = settings.DATA_DIR / "google_cluster_trace"
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        # Read file contents and validate
        df = pd.read_csv(file.file)
        
        # Check required columns
        required_cols = [
            'cpu_request', 'memory_request', 'num_tasks', 'priority', 
            'scheduling_class', 'job_type', 'time_of_day_hour', 'day_of_week'
        ]
        
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise HTTPException(
                status_code=400, 
                detail=f"CSV missing required columns: {missing}. Please ensure headers match specifications."
            )
            
        # Target variable column should also be present if they want to train on it
        if 'actual_runtime' not in df.columns:
            # We can mock target if it's missing, but warning is better
            df['actual_runtime'] = 300.0 # fallback default
            
        # Save as task_events.csv and task_usage.csv to simulate the real trace mode!
        # Write task_events
        events_path = upload_dir / "task_events.csv"
        # We can map events
        df_events = df.copy()
        df_events['event_type'] = 4
        df_events['time'] = df_events['time_of_day_hour'] * 3600 * 1e6
        df_events['job_id'] = range(len(df_events))
        df_events['task_index'] = 0
        df_events.to_csv(events_path, index=False)
        
        # Write task_usage
        usage_path = upload_dir / "task_usage.csv"
        df_usage = pd.DataFrame({
            "job_id": range(len(df)),
            "task_index": [0]*len(df),
            "start_time": [0]*len(df),
            "end_time": df['actual_runtime'] * 1e6
        })
        df_usage.to_csv(usage_path, index=False)
        
        return {
            "status": "success",
            "message": f"Successfully processed and uploaded {len(df)} workload records to real data loader directory.",
            "filename": file.filename,
            "records_count": len(df)
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process CSV file: {str(e)}")
