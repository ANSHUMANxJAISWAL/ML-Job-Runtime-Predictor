import React, { useState } from 'react';
import { useAppStore } from '../store/appStore';
import JobInputForm from '../components/JobInputForm';
import PredictionResult from '../components/PredictionResult';
import SHAPWaterfallChart from '../components/SHAPWaterfallChart';
import WhatIfPanel from '../components/WhatIfPanel';

export default function PredictPage() {
  const { currentPrediction, currentExplanation, selectedModelId, predictionError } = useAppStore();
  const [showExplain, setShowExplain] = useState(false);
  const [showWhatIf, setShowWhatIf] = useState(false);

  return (
    <div className="space-y-6 animate-page-entry">
      {predictionError && (
        <div className="bg-accentRed/10 border border-accentRed/30 rounded-xl p-4 flex items-center justify-between text-xs font-mono text-[#f87171]">
          <span>{predictionError}</span>
        </div>
      )}

      {/* Split main layout */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 w-full">
          <JobInputForm />
        </div>
        <div className="lg:col-span-7 w-full h-full">
          <PredictionResult 
            result={currentPrediction} 
            onToggleExplain={() => setShowExplain(!showExplain)}
            onToggleWhatIf={() => setShowWhatIf(!showWhatIf)}
            isExplainOpen={showExplain}
            isWhatIfOpen={showWhatIf}
          />
        </div>
      </div>

      {/* What-If Simulation Accordion */}
      {showWhatIf && currentPrediction && (
        <div className="w-full">
          <WhatIfPanel 
            baseJob={currentPrediction.feature_values} 
            basePredictionSeconds={currentPrediction.predicted_runtime_seconds}
            modelId={selectedModelId}
          />
        </div>
      )}

      {/* SHAP waterfall chart */}
      {showExplain && currentExplanation && (
        <div className="w-full">
          <SHAPWaterfallChart explanation={currentExplanation} />
        </div>
      )}
    </div>
  );
}
