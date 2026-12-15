import React, { useEffect } from 'react';
import { Loader2, AlertCircle, CheckCircle, Clock } from 'lucide-react';
import { useAppStore } from '../store/appStore';

export default function TrainingProgress() {
  const { trainingStatus, checkTrainingStatus, resetTraining } = useAppStore();

  // Internal polling loop
  useEffect(() => {
    if (!trainingStatus) return;
    const isFinished = trainingStatus.status === 'completed' || trainingStatus.status === 'failed';
    if (isFinished) return;

    const interval = setInterval(() => {
      checkTrainingStatus();
    }, 2000);

    return () => clearInterval(interval);
  }, [trainingStatus, checkTrainingStatus]);

  if (!trainingStatus) return null;

  const { status, progress_percent, current_step, error, metrics } = trainingStatus;
  const isRunning = status === 'running' || status === 'started';
  const isCompleted = status === 'completed';
  const isFailed = status === 'failed';

  // Calculate estimated time remaining (based on 90 seconds average training time)
  const estSecondsRemaining = Math.max(0, Math.round(((100 - progress_percent) / 100) * 90));
  const estMinutes = Math.floor(estSecondsRemaining / 60);
  const estSeconds = estSecondsRemaining % 60;
  const timeStr = estMinutes > 0 ? `${estMinutes}m ${estSeconds}s` : `${estSeconds}s`;

  return (
    <div className="bg-surface rounded-xl border border-customBorder p-6 w-full animate-page-entry">
      <div className="flex justify-between items-start mb-4">
        <div>
          <h3 className="text-lg font-bold text-textPrimary flex items-center gap-2">
            {isRunning && <Loader2 size={16} className="animate-spin text-accentBlue" />}
            {isCompleted && <CheckCircle size={16} className="text-accentGreen" />}
            {isFailed && <AlertCircle size={16} className="text-accentRed" />}
            Model Training Status
          </h3>
          <p className="text-xs text-textSecondary font-mono">Job ID: {trainingStatus.job_id}</p>
        </div>
        
        {isRunning && (
          <div className="flex items-center gap-1 text-xs text-textSecondary bg-[#161b27] px-2.5 py-1 border border-customBorder rounded-md font-mono">
            <Clock size={12} />
            <span>Est: {timeStr}</span>
          </div>
        )}
      </div>

      {/* Progress Bar */}
      <div className="space-y-2">
        <div className="flex justify-between text-xs font-mono">
          <span className="text-textSecondary">Current Step: <strong className="text-textPrimary">{current_step}</strong></span>
          <span className="text-accentBlue font-bold">{progress_percent}%</span>
        </div>
        <div className="w-full bg-surfaceElevated h-3 rounded-full overflow-hidden border border-customBorder/30">
          <div 
            className="bg-accentBlue h-full transition-all duration-500 ease-out"
            style={{ width: `${progress_percent}%` }}
          />
        </div>
      </div>

      {/* Error state */}
      {isFailed && (
        <div className="bg-accentRed/10 border border-accentRed/30 rounded-xl p-4 mt-6">
          <h4 className="text-xs uppercase tracking-wider text-accentRed font-bold font-mono mb-1">Execution Failure</h4>
          <p className="text-xs text-textSecondary font-mono">{error || 'An unexpected error occurred during model fitting.'}</p>
          <button
            onClick={resetTraining}
            className="mt-4 px-3.5 py-1.5 bg-accentRed text-white rounded-lg text-xs font-semibold hover:bg-red-700 transition-colors"
          >
            Acknowledge & Dismiss
          </button>
        </div>
      )}

      {/* Completed state */}
      {isCompleted && (
        <div className="bg-[#10b981]/5 border border-[#10b981]/20 rounded-xl p-4 mt-6">
          <h4 className="text-xs uppercase tracking-wider text-accentGreen font-bold font-mono mb-3">Model Registered Successfully!</h4>
          
          {metrics && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono">
              <div>
                <span className="text-textSecondary block">RMSE</span>
                <span className="text-textPrimary font-semibold">{metrics.rmse?.toFixed(1)}s</span>
              </div>
              <div>
                <span className="text-textSecondary block">MAE</span>
                <span className="text-textPrimary font-semibold">{metrics.mae?.toFixed(1)}s</span>
              </div>
              <div>
                <span className="text-textSecondary block">R²</span>
                <span className="text-textPrimary font-semibold">{metrics.r2?.toFixed(3)}</span>
              </div>
              <div>
                <span className="text-textSecondary block">Baseline Gain</span>
                <span className="text-accentGreen font-semibold">-{metrics.improvement_over_baseline?.toFixed(1)}%</span>
              </div>
            </div>
          )}

          <div className="flex gap-3 mt-5">
            <button
              onClick={resetTraining}
              className="flex-1 py-2 bg-[#059669] hover:bg-[#10b981] text-white rounded-lg text-xs font-semibold shadow transition-all text-center"
            >
              Done
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
