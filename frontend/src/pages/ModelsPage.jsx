import React, { useState, useEffect } from 'react';
import { useAppStore } from '../store/appStore';
import { apiClient } from '../api/client';
import ModelComparisonTable from '../components/ModelComparisonTable';
import TrainingProgress from '../components/TrainingProgress';
import { Play, Settings, Award, Cpu, Clock, Calendar } from 'lucide-react';

export default function ModelsPage() {
  const { 
    models, 
    fetchModels, 
    defaultModelId, 
    setDefaultModel,
    startTraining,
    trainingJobId,
    trainingStatus,
    trainingError
  } = useAppStore();

  const [selectedModelId, setSelectedModelId] = useState(null);
  const [modelDetails, setModelDetails] = useState(null);
  const [loadingDetails, setLoadingDetails] = useState(false);

  // Form states for training
  const [modelType, setModelType] = useState('ensemble');
  const [runHpo, setRunHpo] = useState(false);
  const [hpoTrials, setHpoTrials] = useState(10);
  const [datasetMode, setDatasetMode] = useState('synthetic');

  useEffect(() => {
    fetchModels();
  }, [fetchModels]);

  // Fetch details when a model is selected
  useEffect(() => {
    if (!selectedModelId) return;

    async function loadDetails() {
      setLoadingDetails(true);
      try {
        const details = await apiClient.getModelMetrics(selectedModelId);
        setModelDetails(details);
      } catch (e) {
        console.error("Failed to load model details:", e);
        setModelDetails(null);
      } finally {
        setLoadingDetails(false);
      }
    }
    loadDetails();
  }, [selectedModelId]);

  // Handle launch training
  const handleTrain = (e) => {
    e.preventDefault();
    startTraining({
      model_type: modelType,
      run_hpo: runHpo,
      hpo_trials: parseInt(hpoTrials),
      dataset_mode: datasetMode
    });
  };

  return (
    <div className="space-y-6 animate-page-entry">
      {/* Training active overlay / progress */}
      {trainingStatus && (
        <div className="w-full">
          <TrainingProgress />
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Table (8 cols) */}
        <div className="lg:col-span-8 space-y-6">
          <ModelComparisonTable 
            models={models} 
            onSetDefault={setDefaultModel} 
            onSelectModel={(id) => setSelectedModelId(id)}
            activeDefaultId={defaultModelId}
          />
        </div>

        {/* Right: Config & Training (4 cols) */}
        <div className="lg:col-span-4 space-y-6">
          {/* Training Panel */}
          <div className="bg-surface rounded-xl border border-customBorder p-6 space-y-4">
            <div>
              <h3 className="text-lg font-bold text-textPrimary flex items-center gap-1.5">
                <Settings size={16} className="text-accentBlue" />
                Train New Predictor
              </h3>
              <p className="text-xs text-textSecondary">Fit a custom ML algorithm on synthetic or uploaded cluster traces.</p>
            </div>

            <form onSubmit={handleTrain} className="space-y-4">
              {trainingError && (
                <p role="alert" className="rounded-lg border border-accentRed/30 bg-accentRed/10 p-3 text-xs text-[#f87171]">
                  {trainingError}
                </p>
              )}
              <div>
                <label className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Model Selection</label>
                <select
                  value={modelType}
                  onChange={(e) => setModelType(e.target.value)}
                  className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-sans font-semibold text-textPrimary focus:outline-none focus:border-accentBlue cursor-pointer"
                >
                  <option value="ensemble">Stacking Ensemble (Meta: Ridge)</option>
                  <option value="xgboost">XGBoost Regressor</option>
                  <option value="lightgbm">LightGBM Regressor</option>
                  <option value="random_forest">Random Forest Regressor</option>
                  <option value="linear_reg">Polynomial Linear Reg (Deg 2)</option>
                  <option value="baseline">Median Heuristic Baseline</option>
                </select>
              </div>

              <div>
                <label className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Dataset Origin</label>
                <select
                  value={datasetMode}
                  onChange={(e) => setDatasetMode(e.target.value)}
                  className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-sans font-semibold text-textPrimary focus:outline-none focus:border-accentBlue cursor-pointer"
                >
                  <option value="synthetic">Synthetic workload sample</option>
                  <option value="real">Real Trace / Uploaded Directory</option>
                </select>
              </div>

              {/* HPO Options (Only for XGBoost / Ensemble) */}
              {(modelType === 'xgboost' || modelType === 'ensemble') && (
                <div className="border border-customBorder/50 rounded-xl p-3 space-y-3 bg-[#161b27]/30">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-textSecondary">Run Optuna HPO</span>
                    <input
                      type="checkbox"
                      checked={runHpo}
                      onChange={(e) => setRunHpo(e.target.checked)}
                      className="w-4 h-4 rounded text-accentBlue accent-accentBlue bg-surface border-customBorder cursor-pointer"
                    />
                  </div>

                  {runHpo && (
                    <div>
                      <label className="text-[9px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Optuna Trials (1 - 20)</label>
                      <input
                        type="number"
                        min="10"
                        max="20"
                        value={hpoTrials}
                        onChange={(e) => setHpoTrials(e.target.value)}
                        className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2 font-mono text-textPrimary focus:outline-none focus:border-accentBlue"
                      />
                    </div>
                  )}
                </div>
              )}

              <button
                type="submit"
                disabled={!!trainingJobId}
                className="w-full py-2.5 bg-[#2563eb] hover:bg-[#3b82f6] disabled:bg-[#161b27] disabled:text-textSecondary/40 text-white rounded-lg text-xs font-semibold shadow transition-all flex items-center justify-center gap-2"
              >
                <Play size={12} />
                Fit Model
              </button>
            </form>
          </div>
        </div>
      </div>

      {/* Model Detail Metrics Inspector (if expanded/clicked) */}
      {selectedModelId && (
        <div className="bg-surface rounded-xl border border-customBorder p-6 w-full animate-page-entry">
          <div className="flex items-center justify-between border-b border-customBorder pb-4 mb-6">
            <div>
              <h3 className="text-lg font-bold text-textPrimary flex items-center gap-2">
                <Award size={18} className="text-accentBlue" />
                Algorithm Performance Diagnostics
              </h3>
              <p className="text-xs text-textSecondary">Detailed breakdown for model: <span className="font-mono text-accentBlue font-bold">{selectedModelId}</span></p>
            </div>
            <button 
              onClick={() => setSelectedModelId(null)}
              className="text-xs text-textSecondary hover:text-textPrimary"
            >
              Close Inspector
            </button>
          </div>

          {loadingDetails ? (
            <div className="flex items-center justify-center py-8">
              <Loader2 className="animate-spin text-accentBlue mr-2" size={16} />
              <span className="text-xs text-textSecondary">Loading diagnostics...</span>
            </div>
          ) : modelDetails ? (
            <div className="grid grid-cols-1 md:grid-cols-12 gap-8">
              {/* Core metrics - 4 cols */}
              <div className="md:col-span-4 space-y-4 bg-surfaceElevated border border-customBorder p-4 rounded-xl">
                <h4 className="text-xs uppercase tracking-wider text-textSecondary font-bold font-mono border-b border-customBorder/30 pb-1">Core Metrics</h4>
                
                <div className="space-y-3 text-xs font-mono">
                  <div className="flex justify-between">
                    <span className="text-textSecondary">RMSE:</span>
                    <span className="text-textPrimary font-semibold">{modelDetails.metrics.rmse.toFixed(2)}s</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-textSecondary">MAE:</span>
                    <span className="text-textPrimary font-semibold">{modelDetails.metrics.mae.toFixed(2)}s</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-textSecondary">Median Abs Error:</span>
                    <span className="text-textPrimary font-semibold">{modelDetails.metrics.median_absolute_error.toFixed(2)}s</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-textSecondary">MAPE Error:</span>
                    <span className="text-textPrimary font-semibold">{modelDetails.metrics.mape.toFixed(2)}%</span>
                  </div>
                  <div className="flex justify-between border-t border-customBorder/40 pt-2">
                    <span className="text-textSecondary">R² (Coefficient of Det.):</span>
                    <span className="text-textPrimary font-semibold">{modelDetails.metrics.r2.toFixed(4)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-textSecondary">Dataset Records:</span>
                    <span className="text-textPrimary font-semibold">{modelDetails.dataset_size} logs</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-textSecondary">Cross Val. (CV RMSE):</span>
                    <span className="text-textPrimary font-semibold">
                      {modelDetails.metrics.cv_scores_mean 
                        ? `${modelDetails.metrics.cv_scores_mean.toFixed(4)} ± ${modelDetails.metrics.cv_scores_std?.toFixed(4)}`
                        : 'N/A'
                      }
                    </span>
                  </div>
                </div>
              </div>

              {/* Feature Importance - 5 cols */}
              <div className="md:col-span-5 space-y-4">
                <h4 className="text-xs uppercase tracking-wider text-textSecondary font-bold font-mono border-b border-customBorder/30 pb-1">Internal Feature Importance / Weights</h4>
                <div className="max-h-56 overflow-y-auto space-y-2">
                  {Object.entries(modelDetails.metrics.feature_importances)
                    .sort((a, b) => b[1] - a[1])
                    .slice(0, 8)
                    .map(([feat, imp]) => (
                      <div key={feat} className="text-xs flex items-center justify-between">
                        <span className="text-textSecondary truncate max-w-[140px]" title={feat}>{feat}</span>
                        <div className="flex-1 mx-3 bg-surfaceElevated h-2.5 rounded overflow-hidden">
                          <div 
                            className="bg-accentBlue h-full rounded" 
                            style={{ width: `${imp * 100}%` }}
                          />
                        </div>
                        <span className="font-mono text-textPrimary font-semibold text-[10px]">{imp.toFixed(4)}</span>
                      </div>
                    ))}
                </div>
              </div>

              {/* Info Cards - 3 cols */}
              <div className="md:col-span-3 space-y-4">
                <h4 className="text-xs uppercase tracking-wider text-textSecondary font-bold font-mono border-b border-customBorder/30 pb-1">System Audit</h4>
                
                <div className="space-y-4 text-xs">
                  <div className="flex items-start gap-2.5">
                    <Cpu size={14} className="text-accentBlue shrink-0 mt-0.5" />
                    <div>
                      <span className="text-[10px] text-textSecondary uppercase font-mono block">Model Type</span>
                      <span className="text-textPrimary font-semibold font-sans">{modelDetails.type.toUpperCase()}</span>
                    </div>
                  </div>

                  <div className="flex items-start gap-2.5">
                    <Clock size={14} className="text-accentBlue shrink-0 mt-0.5" />
                    <div>
                      <span className="text-[10px] text-textSecondary uppercase font-mono block">Training Time</span>
                      <span className="text-textPrimary font-semibold font-sans">{modelDetails.metrics.training_time_seconds.toFixed(2)} seconds</span>
                    </div>
                  </div>

                  <div className="flex items-start gap-2.5">
                    <Calendar size={14} className="text-accentBlue shrink-0 mt-0.5" />
                    <div>
                      <span className="text-[10px] text-textSecondary uppercase font-mono block">Registered Timestamp</span>
                      <span className="text-textPrimary font-semibold font-mono text-[10px]">{modelDetails.trained_at}</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="text-center py-6 text-textSecondary text-xs">
              Failed to load diagnostic metrics.
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function Loader2({ className, size }) {
  return (
    <svg 
      className={`animate-spin ${className}`} 
      xmlns="http://www.w3.org/2000/svg" 
      fill="none" 
      viewBox="0 0 24 24"
      width={size}
      height={size}
    >
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
    </svg>
  );
}
