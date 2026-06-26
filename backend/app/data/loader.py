import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
from app.config import settings

def load_google_cluster_trace_real(data_dir: Path) -> Optional[pd.DataFrame]:
    """
    Attempts to load and join real Google Cluster Trace 2019 dataset if available.
    
    Expected schema:
    task_events.csv:
        - time (timestamp in micros)
        - job_id (unique job identifier)
        - task_index (task index within job)
        - event_type (event codes: 0-SUBMIT, 4-FINISH, etc.)
        - cpu_request (cpu request)
        - memory_request (memory request)
        - priority (0-11 priority levels)
        - scheduling_class (0-3 scheduling class)
    
    task_usage.csv:
        - start_time (start time in micros)
        - end_time (end time in micros)
        - job_id
        - task_index
    """
    events_path = data_dir / "task_events.csv"
    usage_path = data_dir / "task_usage.csv"
    
    if not (events_path.exists() and usage_path.exists()):
        return None
        
    try:
        # Load event scheduling metadata
        events = pd.read_csv(events_path)
        # Load resource consumption runtime metadata
        usage = pd.read_csv(usage_path)
        
        # Filter to completed tasks (event_type == 4)
        completed_events = events[events['event_type'] == 4]
        
        # Join events and usage on job_id and task_index
        merged = pd.merge(
            completed_events, 
            usage, 
            on=['job_id', 'task_index'], 
            suffixes=('_event', '_usage')
        )
        
        # Calculate actual runtime in seconds (Google trace times are typically in microseconds)
        merged['actual_runtime'] = (merged['end_time'] - merged['start_time']) / 1e6
        
        # Filter invalid runtimes
        merged = merged[merged['actual_runtime'] > 0]
        
        # Map or engineer missing fields if needed
        if 'num_tasks' not in merged.columns:
            # Estimate tasks count from event aggregates
            task_counts = merged.groupby('job_id')['task_index'].nunique().to_dict()
            merged['num_tasks'] = merged['job_id'].map(task_counts).fillna(1).astype(int)
            
        if 'job_type' not in merged.columns:
            # Map based on priority and scheduling class
            def infer_job_type(row):
                if row['priority'] >= 9:
                    return 'production'
                elif row['scheduling_class'] >= 2:
                    return 'service'
                else:
                    return 'batch'
            merged['job_type'] = merged.apply(infer_job_type, axis=1)
            
        # Standardize columns to expected input schema
        # Generate time of day and day of week from time
        merged['time_of_day_hour'] = ((merged['time'] / 1e6) // 3600 % 24).astype(int)
        merged['day_of_week'] = ((merged['time'] / 1e6) // 86400 % 7).astype(int)
        
        # Keep relevant columns
        cols = [
            'cpu_request', 'memory_request', 'num_tasks', 'priority', 
            'scheduling_class', 'job_type', 'time_of_day_hour', 'day_of_week', 
            'actual_runtime'
        ]
        
        df = merged[cols].dropna()
        df['log_runtime'] = np.log1p(df['actual_runtime'])
        return df
    except Exception as e:
        print(f"Error loading real Google Cluster trace data: {e}. Falling back to synthetic...")
        return None


def generate_synthetic_data(size: int = 3000, seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic synthetic ML workload records matching the
    statistical distributions of the Google Cluster Trace dataset.
    """
    np.random.seed(seed)
    
    # 1. cpu_request: LogNormal(mean=0.1, sigma=1.2), clipped to [0.001, 96]
    cpu_request = np.random.lognormal(mean=0.1, sigma=1.2, size=size)
    cpu_request = np.clip(cpu_request, 0.001, 96.0)
    
    # 2. memory_request: LogNormal(mean=0.05, sigma=1.4), clipped to [0.001, 512]
    memory_request = np.random.lognormal(mean=0.05, sigma=1.4, size=size)
    memory_request = np.clip(memory_request, 0.001, 512.0)
    
    # 3. priority: Discrete uniform over [0,1,2,3,4,5,6,7,8,9,10,11]
    priority = np.random.randint(0, 12, size=size)
    
    # 4. num_tasks: ZipF(a=1.8) clipped to [1, 1000]
    # np.random.zipf generates integers >= 1
    num_tasks = np.random.zipf(a=1.8, size=size)
    num_tasks = np.clip(num_tasks, 1, 1000)
    
    # 5. scheduling_class: Discrete {0:40%, 1:30%, 2:20%, 3:10%}
    scheduling_class = np.random.choice([0, 1, 2, 3], size=size, p=[0.4, 0.3, 0.2, 0.1])
    
    # 6. job_type: Discrete {"batch":50%, "service":30%, "production":20%}
    job_type = np.random.choice(["batch", "service", "production"], size=size, p=[0.5, 0.3, 0.2])
    
    # 7. time_of_day_hour: diurnal pattern (more jobs 9am-6pm)
    hour_probs = np.array([0.015]*9 + [0.065]*10 + [0.02]*5)
    hour_probs = hour_probs / hour_probs.sum()
    time_of_day_hour = np.random.choice(np.arange(24), size=size, p=hour_probs)
    
    # 8. day_of_week: fewer jobs on weekends (0-4: weekdays, 5-6: weekends)
    day_probs = np.array([0.17]*5 + [0.075]*2)
    day_probs = day_probs / day_probs.sum()
    day_of_week = np.random.choice(np.arange(7), size=size, p=day_probs)
    
    # Target (actual_runtime) factors
    base_time = np.random.lognormal(mean=np.log(300), sigma=2.0, size=size)
    cpu_factor = 1.0 + 0.8 * np.log1p(cpu_request)
    memory_factor = 1.0 + 0.5 * np.log1p(memory_request)
    
    # priority_factor: 1.5 if priority < 3 else (1.0 if priority < 9 else 0.7)
    priority_factor = np.zeros(size)
    priority_factor[priority < 3] = 1.5
    priority_factor[(priority >= 3) & (priority < 9)] = 1.0
    priority_factor[priority >= 9] = 0.7
    
    task_count_factor = num_tasks ** 0.6
    noise = np.random.lognormal(mean=0.0, sigma=0.3, size=size)
    
    actual_runtime = base_time * cpu_factor * memory_factor * priority_factor * task_count_factor * noise
    
    # Make sure runtimes are at least 1 second
    actual_runtime = np.maximum(actual_runtime, 1.0)
    
    df = pd.DataFrame({
        "cpu_request": cpu_request,
        "memory_request": memory_request,
        "num_tasks": num_tasks,
        "priority": priority,
        "scheduling_class": scheduling_class,
        "job_type": job_type,
        "time_of_day_hour": time_of_day_hour,
        "day_of_week": day_of_week,
        "actual_runtime": actual_runtime,
        "log_runtime": np.log1p(actual_runtime)
    })
    
    return df


def load_dataset(mode: str = "synthetic", data_dir: Path = settings.DATA_DIR) -> pd.DataFrame:
    """
    Unified dataset loading function. Falls back to synthetic if mode="real" but files are absent.
    """
    if mode == "real":
        df = load_google_cluster_trace_real(data_dir / "google_cluster_trace")
        if df is not None:
            return df
        print("Real data files missing or failed to load. Falling back to synthetic...")
    
    return generate_synthetic_data()
