import React, { useState } from 'react';
import { ScatterChart, Scatter, XAxis, YAxis, ZAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Legend } from 'recharts';
import { format_runtime_human } from '../api/client';

export default function ResidualPlot({ data = [] }) {
  const [plotView, setPlotView] = useState('predicted_vs_actual'); // 'predicted_vs_actual' or 'residual_vs_predicted'

  if (!data || data.length === 0) {
    return (
      <div className="flex items-center justify-center h-80 bg-surface rounded-xl border border-customBorder">
        <p className="text-textSecondary text-sm">No scatter residuals data available.</p>
      </div>
    );
  }

  // Pre-process points to add log fields and residuals
  const processedData = data.map(pt => {
    const actual = pt.actual;
    const predicted = pt.predicted;
    const residual = predicted - actual;
    
    // Log scale variables for display on logarithmic axes
    const logActual = Math.log10(Math.max(1, actual));
    const logPredicted = Math.log10(Math.max(1, predicted));
    const logResidual = residual;
    
    return {
      ...pt,
      actual,
      predicted,
      residual,
      logActual,
      logPredicted,
      logResidual,
      formattedActual: format_runtime_human(actual),
      formattedPredicted: format_runtime_human(predicted),
      formattedResidual: (residual >= 0 ? '+' : '') + format_runtime_human(residual)
    };
  });

  // Group by job_type for legend / color rendering
  const jobTypes = ['batch', 'service', 'production'];
  const colors = {
    batch: '#2563eb',       // Blue
    service: '#d97706',     // Amber
    production: '#059669',  // Green
  };

  const getScatterData = (type) => {
    return processedData.filter(d => d.job_type === type);
  };

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const info = payload[0].payload;
      return (
        <div className="bg-[#161b27] border border-[#1e2535] p-3 rounded-lg shadow-xl text-xs font-mono">
          <p className="text-textPrimary font-semibold mb-1 uppercase text-[10px] tracking-wider text-accentBlue">
            Job Type: {info.job_type}
          </p>
          <p className="text-textSecondary">Actual: <span className="text-textPrimary">{info.formattedActual}</span></p>
          <p className="text-textSecondary">Predicted: <span className="text-textPrimary">{info.formattedPredicted}</span></p>
          <p className={`text-textSecondary ${info.residual >= 0 ? 'text-[#3b82f6]' : 'text-[#10b981]'}`}>
            Residual: {info.formattedResidual}
          </p>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="bg-surface rounded-xl border border-customBorder p-6 w-full">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-6">
        <div>
          <h3 className="text-lg font-bold text-textPrimary">Model Residual & Performance Analysis</h3>
          <p className="text-xs text-textSecondary">
            Visualizes prediction errors. Closer to the reference lines indicates superior accuracy.
          </p>
        </div>
        
        {/* Toggle Switches */}
        <div className="flex bg-[#161b27] p-1 rounded-lg border border-customBorder self-start">
          <button
            onClick={() => setPlotView('predicted_vs_actual')}
            className={`px-3 py-1.5 rounded-md text-xs font-medium transition-all ${
              plotView === 'predicted_vs_actual'
                ? 'bg-accentBlue text-white shadow'
                : 'text-textSecondary hover:text-textPrimary'
            }`}
          >
            Predicted vs Actual
          </button>
          <button
            onClick={() => setPlotView('residual_vs_predicted')}
            className={`px-3 py-1.5 rounded-md text-xs font-medium transition-all ${
              plotView === 'residual_vs_predicted'
                ? 'bg-accentBlue text-white shadow'
                : 'text-textSecondary hover:text-textPrimary'
            }`}
          >
            Residual vs Predicted
          </button>
        </div>
      </div>

      <div className="h-80 w-full">
        {plotView === 'predicted_vs_actual' ? (
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 10, right: 30, bottom: 20, left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2535" />
              <XAxis
                type="number"
                dataKey="logActual"
                name="Actual Runtime"
                stroke="#64748b"
                fontSize={9}
                tickFormatter={(v) => format_runtime_human(Math.pow(10, v))}
                label={{ value: 'Actual Runtime (Log Scale)', position: 'insideBottom', offset: -10, fill: '#64748b', fontSize: 10 }}
              />
              <YAxis
                type="number"
                dataKey="logPredicted"
                name="Predicted Runtime"
                stroke="#64748b"
                fontSize={9}
                tickFormatter={(v) => format_runtime_human(Math.pow(10, v))}
                label={{ value: 'Predicted Runtime (Log Scale)', angle: -90, position: 'insideLeft', offset: 0, fill: '#64748b', fontSize: 10 }}
              />
              <Tooltip content={<CustomTooltip />} />
              <Legend verticalAlign="top" height={36} />
              
              {jobTypes.map(jt => (
                <Scatter
                  key={jt}
                  name={jt.toUpperCase()}
                  data={getScatterData(jt)}
                  fill={colors[jt]}
                  shape="circle"
                  line={false}
                />
              ))}
              
              {/* Perfect prediction line y = x */}
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 5, y: 5 }]} stroke="#dc2626" strokeWidth={1.5} strokeDasharray="5 5" label={{ value: 'Ideal Fit', fill: '#dc2626', fontSize: 9, position: 'insideTopLeft' }} />
            </ScatterChart>
          </ResponsiveContainer>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 10, right: 30, bottom: 20, left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2535" />
              <XAxis
                type="number"
                dataKey="logPredicted"
                name="Predicted Runtime"
                stroke="#64748b"
                fontSize={9}
                tickFormatter={(v) => format_runtime_human(Math.pow(10, v))}
                label={{ value: 'Predicted Runtime (Log Scale)', position: 'insideBottom', offset: -10, fill: '#64748b', fontSize: 10 }}
              />
              <YAxis
                type="number"
                dataKey="residual"
                name="Residual"
                stroke="#64748b"
                fontSize={9}
                tickFormatter={(v) => (v >= 0 ? '+' : '') + format_runtime_human(v)}
                label={{ value: 'Residual (s) [Predicted - Actual]', angle: -90, position: 'insideLeft', offset: -5, fill: '#64748b', fontSize: 10 }}
              />
              <Tooltip content={<CustomTooltip />} />
              <Legend verticalAlign="top" height={36} />
              
              {jobTypes.map(jt => (
                <Scatter
                  key={jt}
                  name={jt.toUpperCase()}
                  data={getScatterData(jt)}
                  fill={colors[jt]}
                  shape="circle"
                  line={false}
                />
              ))}
              
              {/* Perfect prediction line y = 0 */}
              <ReferenceLine y={0} stroke="#dc2626" strokeWidth={1.5} strokeDasharray="5 5" label={{ value: 'Zero Error', fill: '#dc2626', fontSize: 9, position: 'top' }} />
            </ScatterChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}
