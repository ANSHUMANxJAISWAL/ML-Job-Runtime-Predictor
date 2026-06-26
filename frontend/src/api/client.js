import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const API_URL = `${API_BASE}/api/v1`;

const api = axios.create({
  baseURL: API_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const apiClient = {
  // Predictions
  predict: (jobData) => api.post('/predict', jobData).then(res => res.data),
  predictBatch: (batchData) => api.post('/predict/batch', batchData).then(res => res.data),
  
  // Training
  startTraining: (config) => api.post('/train', config).then(res => res.data),
  getTrainingStatus: (jobId) => api.get(`/train/status/${jobId}`).then(res => res.data),
  
  // Models
  listModels: () => api.get('/models').then(res => res.data),
  getModelMetrics: (modelId) => api.get(`/models/${modelId}/metrics`).then(res => res.data),
  setDefaultModel: (modelId) => api.post(`/models/${modelId}/set-default`).then(res => res.data),
  
  // Explainability
  explainLocal: (jobData) => api.post('/explain', jobData).then(res => res.data),
  explainGlobal: (modelId = 'default') => api.get(`/explain/global`, { params: { model_id: modelId } }).then(res => res.data),
  explainWhatIf: (whatifData, modelId = 'default') => api.post('/explain/whatif', whatifData, { params: { model_id: modelId } }).then(res => res.data),
  
  // Dataset
  getDataStats: (mode = 'synthetic') => api.get('/data/stats', { params: { mode } }).then(res => res.data),
  getDataSample: (mode = 'synthetic') => api.get('/data/sample', { params: { mode } }).then(res => res.data),
  uploadDataset: (formData) => api.post('/data/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  }).then(res => res.data),
};

export function format_runtime_human(seconds) {
  const secs = Math.max(0, Number(seconds));
  let h = Math.floor(secs / 3600);
  let m = Math.floor((secs % 3600) / 60);
  let s = Math.round(secs % 60);

  if (s === 60) {
    s = 0;
    m += 1;
  }
  if (m === 60) {
    m = 0;
    h += 1;
  }

  const parts = [];
  if (h > 0) {
    parts.push(`${h}h`);
  }
  if (m > 0 || h > 0) {
    parts.push(`${m}m`);
  }
  parts.push(`${s}s`);

  return parts.join(' ');
}
