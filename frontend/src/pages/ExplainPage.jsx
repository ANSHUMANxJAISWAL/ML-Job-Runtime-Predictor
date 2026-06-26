import React, { useState, useEffect } from 'react';
import { useAppStore } from '../store/appStore';
import { apiClient } from '../api/client';
import FeatureImportanceBar from '../components/FeatureImportanceBar';
import ResidualPlot from '../components/ResidualPlot';
import { Loader2, Info } from 'lucide-react';

export default function ExplainPage() {
  const { models, selectedModelId, setSelectedModelId } = useAppStore();
  const [globalShap, setGlobalShap] = useState(null);
  const [interactions, setInteractions] = useState([]);
  const [residuals, setResiduals] = useState([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    async function loadExplainMetrics() {
      setLoading(true);
      try {
        const [shapRes, metricsRes] = await Promise.all([
          apiClient.explainGlobal(selectedModelId),
          apiClient.getModelMetrics(selectedModelId)
        ]);
        
        setGlobalShap(shapRes.feature_importances || []);
        setInteractions(shapRes.interaction_effects || []);
        setResiduals(metricsRes.metrics?.test_residuals_sample || []);
      } catch (e) {
        console.error("Failed to load global model explanations:", e);
        setGlobalShap([]);
        setInteractions([]);
        setResiduals([]);
      } finally {
        setLoading(false);
      }
    }
    
    loadExplainMetrics();
  }, [selectedModelId]);

  return (
    <div className="space-y-6 animate-page-entry">
      {/* Model Selection Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 bg-surface rounded-xl border border-customBorder p-4">
        <div>
          <h2 className="text-xl font-bold text-textPrimary">Model Interpretability Console</h2>
          <p className="text-xs text-textSecondary">Investigate global importance profiles, prediction error scatter states, and feature correlations.</p>
        </div>
        
        <div className="flex items-center gap-2 w-full sm:w-auto">
          <span className="text-xs text-textSecondary font-mono font-semibold whitespace-nowrap">Active Model:</span>
          <select
            value={selectedModelId}
            onChange={(e) => setSelectedModelId(e.target.value)}
            className="bg-[#161b27] border border-customBorder rounded-lg text-xs px-3 py-2 font-sans font-semibold text-textPrimary focus:outline-none focus:border-accentBlue cursor-pointer w-full sm:w-56"
          >
            <option value="default">System Default</option>
            {models.filter(m => m.type !== 'baseline').map(m => (
              <option key={m.id} value={m.id}>{m.name}</option>
            ))}
          </select>
        </div>
      </div>

      {loading ? (
        <div className="flex flex-col items-center justify-center h-80 bg-surface rounded-xl border border-customBorder">
          <Loader2 className="animate-spin text-accentBlue mb-3" size={24} />
          <p className="text-xs text-textSecondary">Loading model interpretability data...</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left: Importance Chart (7 cols) */}
          <div className="lg:col-span-7">
            <FeatureImportanceBar importances={globalShap} />
          </div>

          {/* Right: Interaction effects table (5 cols) */}
          <div className="lg:col-span-5 bg-surface rounded-xl border border-customBorder p-6 flex flex-col justify-between">
            <div>
              <div className="mb-4">
                <h3 className="text-lg font-bold text-textPrimary">Feature Interaction Strengths</h3>
                <p className="text-xs text-textSecondary">Top joint interaction weights computed via SHAP interaction values.</p>
              </div>

              {interactions.length > 0 ? (
                <div className="border border-customBorder rounded-lg overflow-hidden">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-[#161b27] text-textSecondary border-b border-customBorder">
                      <tr>
                        <th className="p-3">Feature Pair</th>
                        <th className="p-3 text-right">Strength</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-customBorder">
                      {interactions.map((pair, index) => (
                        <tr key={index} className="hover:bg-surfaceElevated text-textSecondary">
                          <td className="p-3 text-textPrimary font-sans font-semibold">
                            {pair.feature_a} <span className="text-accentBlue font-mono text-[9px] px-1 font-normal">&times;</span> {pair.feature_b}
                          </td>
                          <td className="p-3 text-right font-bold text-textPrimary">{pair.interaction_strength.toFixed(5)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="text-center py-12 border border-dashed border-customBorder rounded-lg">
                  <p className="text-xs text-textSecondary">No feature interaction effects cached for this model type.</p>
                </div>
              )}
            </div>

            <div className="mt-4 bg-[#161b27]/30 border border-customBorder/60 rounded-lg p-3 flex gap-2">
              <Info size={14} className="text-accentBlue shrink-0 mt-0.5" />
              <p className="text-[10px] text-textSecondary leading-normal">
                Interaction values measure the joint impact of feature pairs on predictions, accounting for relationships not explained by features independently.
              </p>
            </div>
          </div>

          {/* Bottom: Residual Plot (12 cols) */}
          <div className="lg:col-span-12">
            <ResidualPlot data={residuals} />
          </div>
        </div>
      )}
    </div>
  );
}
