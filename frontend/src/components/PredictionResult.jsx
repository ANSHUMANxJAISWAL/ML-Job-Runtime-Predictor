import React, { useState, useEffect } from 'react';
import { HelpCircle, ChevronRight, BarChart2, Cpu, DollarSign } from 'lucide-react';
import { format_runtime_human } from '../api/client';
import ConfidenceGauge from './ConfidenceGauge';

export default function PredictionResult({ result, onToggleExplain, onToggleWhatIf, isExplainOpen, isWhatIfOpen }) {
  const [displaySeconds, setDisplaySeconds] = useState(0);

  // Extract variables
  const {
    predicted_runtime_seconds = 0,
    predicted_runtime_human = '0s',
    lower_bound_seconds = 0,
    upper_bound_seconds = 0,
    confidence_level = 0.95,
    uncertainty_score = 0.0,
    uncertainty_label = 'Low',
    model_used = 'N/A',
    feature_values = {}
  } = result || {};

  // Count up animation for predicted runtime seconds
  useEffect(() => {
    if (!predicted_runtime_seconds) return;

    let start = 0;
    const end = predicted_runtime_seconds;
    const duration = 500; // 500ms count-up
    const startTime = performance.now();

    let animationFrame;

    const animate = (currentTime) => {
      const elapsed = currentTime - startTime;
      const progress = Math.min(elapsed / duration, 1);

      // easeOutQuad
      const easeProgress = progress * (2 - progress);
      const currentVal = start + (end - start) * easeProgress;
      setDisplaySeconds(currentVal);

      if (progress < 1) {
        animationFrame = requestAnimationFrame(animate);
      } else {
        setDisplaySeconds(end);
      }
    };

    animationFrame = requestAnimationFrame(animate);

    return () => cancelAnimationFrame(animationFrame);
  }, [predicted_runtime_seconds]);

  if (!result) {
    return (
      <div className="flex flex-col items-center justify-center h-full min-h-[350px] bg-surface rounded-xl border border-customBorder p-6 text-center">
        <Cpu size={40} className="text-textSecondary/40 mb-3 animate-pulse" />
        <h3 className="text-lg font-bold text-textPrimary mb-1">Awaiting Job Configuration</h3>
        <p className="text-xs text-textSecondary max-w-sm">
          Fill out the resource details on the left and trigger prediction to compute expected execution runtimes and explainability.
        </p>
      </div>
    );
  }

  // Cost calculation: cost = predicted_runtime * cpu_request * 0.048 per core-hour
  const cpuCores = feature_values.cpu_request || 1.0;
  const costPerHour = 0.048;
  const runtimeHours = predicted_runtime_seconds / 3600.0;
  const estimatedCost = runtimeHours * cpuCores * costPerHour;
  const formattedCost = estimatedCost < 0.0001 ? '$< 0.0001' : `$${estimatedCost.toFixed(4)}`;

  // Bar limits for confidence interval visualization
  const maxLimit = upper_bound_seconds * 1.2;
  const lowerPct = (lower_bound_seconds / maxLimit) * 100;
  const predPct = (predicted_runtime_seconds / maxLimit) * 100;
  const upperPct = (upper_bound_seconds / maxLimit) * 100;

  // Determine CI color based on uncertainty level
  const zoneColors = {
    Low: 'bg-accentGreen',
    Medium: 'bg-accentAmber',
    High: 'bg-accentRed',
  };
  const ciColor = zoneColors[uncertainty_label] || 'bg-accentBlue';

  return (
    <div className="bg-surface rounded-xl border border-customBorder p-6 w-full space-y-6 animate-page-entry">
      <div className="flex justify-between items-start border-b border-customBorder pb-4">
        <div>
          <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block">Estimated Runtime</span>
          <h2 className="text-4xl font-bold font-mono text-textPrimary tracking-tight mt-1">
            {format_runtime_human(displaySeconds)}
          </h2>
          <span className="text-[10px] text-textSecondary font-mono block mt-1">
            Algorithm: <strong className="text-accentBlue">{model_used}</strong>
          </span>
        </div>
        
        {/* Cost Badge */}
        <div className="bg-[#161b27] border border-customBorder rounded-xl p-3 text-right">
          <span className="text-[9px] text-textSecondary uppercase tracking-wider font-semibold font-mono block">Estimated Compute Cost</span>
          <span className="text-sm font-bold font-mono text-accentGreen flex items-center justify-end gap-0.5">
            <DollarSign size={14} className="text-accentGreen" />
            {formattedCost.replace('$', '')}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
        {/* Semicircle Uncertainty Gauge */}
        <div className="md:col-span-5 flex justify-center">
          <ConfidenceGauge score={uncertainty_score} label={uncertainty_label} />
        </div>

        {/* Confidence Interval breakdown */}
        <div className="md:col-span-7 space-y-4">
          <h4 className="text-xs uppercase tracking-wider text-textSecondary font-semibold font-mono">Uncertainty Bounds</h4>
          
          {/* Symmetrical bar chart */}
          <div className="relative w-full h-8 bg-surfaceElevated border border-customBorder/40 rounded-lg overflow-hidden flex items-center">
            {/* Lower to Upper Bound Filled Area */}
            <div 
              className={`absolute h-full ${ciColor} opacity-20 transition-all duration-700 ease-out`}
              style={{ left: `${lowerPct}%`, width: `${upperPct - lowerPct}%` }}
            />
            
            {/* Perfect predicted indicator point */}
            <div 
              className="absolute w-2 h-6 bg-textPrimary rounded-full -translate-x-1/2 z-10 transition-all duration-700 ease-out"
              style={{ left: `${predPct}%` }}
              title={`Expected: ${predicted_runtime_human}`}
            />
            
            {/* Bound limits ticks lines */}
            <div 
              className="absolute w-0.5 h-full bg-textSecondary/40 -translate-x-1/2 transition-all duration-700 ease-out"
              style={{ left: `${lowerPct}%` }}
            />
            <div 
              className="absolute w-0.5 h-full bg-textSecondary/40 -translate-x-1/2 transition-all duration-700 ease-out"
              style={{ left: `${upperPct}%` }}
            />
          </div>

          <div className="grid grid-cols-3 gap-2 text-center text-[10px] font-mono text-textSecondary">
            <div className="text-left">
              <span className="block font-sans text-textSecondary">Best Case (10%)</span>
              <strong className="text-textPrimary text-xs">{format_runtime_human(lower_bound_seconds)}</strong>
            </div>
            <div className="text-center">
              <span className="block font-sans text-textSecondary">Expected (Avg)</span>
              <strong className="text-accentBlue text-xs">{predicted_runtime_human}</strong>
            </div>
            <div className="text-right">
              <span className="block font-sans text-textSecondary">Worst Case (90%)</span>
              <strong className="text-textPrimary text-xs">{format_runtime_human(upper_bound_seconds)}</strong>
            </div>
          </div>
          
          <p className="text-[10px] text-textSecondary leading-relaxed">
            There is a <span className="text-textPrimary font-semibold">{(confidence_level * 100).toFixed(0)}% probability</span> that the job execution will finish between the best case and worst case estimates.
          </p>
        </div>
      </div>

      {/* Accordion Buttons */}
      <div className="flex flex-col sm:flex-row gap-3 border-t border-customBorder pt-4 mt-6">
        <button
          onClick={onToggleExplain}
          className={`flex-1 flex items-center justify-center gap-1.5 py-2.5 rounded-lg text-xs font-semibold border transition-all ${
            isExplainOpen 
              ? 'bg-accentBlue border-transparent text-white' 
              : 'border-customBorder hover:border-accentBlue text-textSecondary hover:text-accentBlue'
          }`}
        >
          <BarChart2 size={13} />
          {isExplainOpen ? 'Hide SHAP Attribution' : 'Explain this Prediction'}
        </button>
        
        <button
          onClick={onToggleWhatIf}
          disabled={!predicted_runtime_seconds}
          className={`flex-1 flex items-center justify-center gap-1.5 py-2.5 rounded-lg text-xs font-semibold border transition-all ${
            isWhatIfOpen 
              ? 'bg-accentBlue border-transparent text-white' 
              : 'border-customBorder hover:border-accentBlue text-textSecondary hover:text-accentBlue'
          }`}
        >
          <ChevronRight size={13} className={`transform transition-transform ${isWhatIfOpen ? 'rotate-90' : ''}`} />
          {isWhatIfOpen ? 'Close Playground' : 'What-If Analysis'}
        </button>
      </div>
    </div>
  );
}
