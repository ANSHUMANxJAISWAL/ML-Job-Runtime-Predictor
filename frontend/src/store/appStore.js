import { create } from 'zustand';
import { apiClient } from '../api/client';

export const useAppStore = create((set, get) => ({
  // Active Tab
  activeTab: 'predict',
  setActiveTab: (tab) => set({ activeTab: tab }),

  // Models State
  models: [],
  defaultModelId: 'default',
  selectedModelId: 'default',
  modelsLoading: false,
  fetchModels: async () => {
    set({ modelsLoading: true });
    try {
      const data = await apiClient.listModels();
      const defaultModel = data.find(m => m.is_default);
      set({ 
        models: data, 
        defaultModelId: defaultModel ? defaultModel.id : 'default',
        modelsLoading: false 
      });
    } catch (err) {
      console.error('Failed to fetch models:', err);
      set({ modelsLoading: false });
    }
  },
  setSelectedModelId: (id) => set({ selectedModelId: id }),
  setDefaultModel: async (modelId) => {
    try {
      await apiClient.setDefaultModel(modelId);
      await get().fetchModels();
    } catch (err) {
      console.error('Failed to set default model:', err);
    }
  },

  // Prediction State
  predictionLoading: false,
  currentPrediction: null,
  currentJob: null,
  currentExplanation: null,
  predictionError: null,
  predictJob: async (jobData) => {
    set({ predictionLoading: true, predictionError: null });
    try {
      // Set the model ID from store setting if not overridden
      const fullData = { ...jobData, model_id: get().selectedModelId };
      const prediction = await apiClient.predict(fullData);
      set({ currentPrediction: prediction, currentJob: fullData });
      
      // Proactively fetch local explanation
      try {
        const explanation = await apiClient.explainLocal(fullData);
        set({ currentExplanation: explanation });
      } catch (e) {
        console.warn('Local SHAP attribution failed:', e);
        set({ currentExplanation: null });
      }
      
      set({ predictionLoading: false });
    } catch (err) {
      console.error('Prediction failed:', err);
      set({ 
        predictionError: err.response?.data?.detail || 'Prediction failed. Model may still be pre-training.', 
        predictionLoading: false 
      });
    }
  },

  // Dataset statistics
  datasetStats: null,
  datasetSample: [],
  datasetLoading: false,
  datasetError: null,
  fetchDatasetInfo: async (mode = 'synthetic') => {
    set({ datasetLoading: true, datasetError: null });
    try {
      const [stats, sample] = await Promise.all([
        apiClient.getDataStats(mode),
        apiClient.getDataSample(mode)
      ]);
      set({ datasetStats: stats, datasetSample: sample, datasetLoading: false });
    } catch (err) {
      console.error('Failed to load dataset details:', err);
      set({
        datasetLoading: false,
        datasetStats: null,
        datasetSample: [],
        datasetError: err.response?.data?.detail || 'Could not load this dataset. Please retry.'
      });
    }
  },

  // Training state
  trainingLoading: false,
  trainingJobId: null,
  trainingStatus: null,
  trainingError: null,
  startTraining: async (config) => {
    set({ trainingLoading: true, trainingStatus: null, trainingError: null });
    try {
      const response = await apiClient.startTraining(config);
      set({ 
        trainingJobId: response.job_id, 
        trainingLoading: false,
        trainingStatus: {
          job_id: response.job_id,
          status: 'started',
          progress_percent: 0,
          current_step: 'Queued'
        }
      });
    } catch (err) {
      console.error('Failed to start training:', err);
      set({
        trainingLoading: false,
        trainingError: err.response?.data?.detail || 'Could not start model training.'
      });
    }
  },
  checkTrainingStatus: async () => {
    const jobId = get().trainingJobId;
    if (!jobId) return;
    
    try {
      const status = await apiClient.getTrainingStatus(jobId);
      set({ trainingStatus: status });
      if (status.status === 'completed' || status.status === 'failed') {
        // Refresh models list upon completion
        set({ trainingJobId: null });
        get().fetchModels();
      }
    } catch (err) {
      console.error('Failed to check training status:', err);
      if (err.response?.status === 404) {
        set({ trainingJobId: null, trainingStatus: {
          job_id: jobId,
          status: 'failed',
          progress_percent: 0,
          current_step: 'Training status is unavailable. The backend may have restarted.',
          error: 'Training jobs are held in memory and are lost when the backend restarts.'
        } });
      }
    }
  },
  resetTraining: () => set({ trainingJobId: null, trainingStatus: null })
}));
