import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { format_runtime_human } from '../api/client';

export default function SHAPWaterfallChart({ explanation }) {
  if (!explanation || !explanation.shap_values || explanation.shap_values.length === 0) {
    return (
      <div className="flex items-center justify-center h-64 bg-surface rounded-xl border border-customBorder">
        <p className="text-textSecondary text-sm">No explanation available for this model type.</p>
      </div>
    );
  }

  const { base_value, predicted_value, shap_values } = explanation;
  
  // Format seconds to human label for tooltips
  const formatSeconds = (sec) => {
    const prefix = sec >= 0 ? '+' : '';
    // Format abs value, prepend sign
    const val = format_runtime_human_local(Math.abs(sec));
    return `${prefix}${sec < 0 ? '-' : ''}${val}`;
  };

  const format_runtime_human_local = (seconds) => {
    seconds = Math.max(0, seconds);
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    const s = Math.round(seconds % 60);
    if (h > 0) return `${h}h ${m}m ${s}s`;
    if (m > 0) return `${m}m ${s}s`;
    return `${s}s`;
  };

  // Process data for waterfall rendering
  // Select top 8 features by absolute contribution, group the rest into 'Other Features'
  const sortedShap = [...shap_values].sort((a, b) => Math.abs(b.shap_contribution) - Math.abs(a.shap_contribution));
  const top8 = sortedShap.slice(0, 8);
  const remaining = sortedShap.slice(8);
  
  const processedFeatures = [...top8];
  if (remaining.length > 0) {
    const otherContribution = remaining.reduce((sum, item) => sum + item.shap_contribution, 0);
    processedFeatures.push({
      feature: 'Other Features',
      value: 'N/A',
      shap_contribution: otherContribution
    });
  }

  // Build cumulative ranges
  const chartData = [];
  let cumulative = base_value;

  // 1. Base Value
  chartData.push({
    name: 'Base Value (Avg)',
    rawFeature: 'base_value',
    displayValue: base_value,
    range: [0, base_value],
    color: '#475569', // Gray-600
    displayValStr: format_runtime_human_local(base_value)
  });

  // 2. Contributions
  processedFeatures.forEach(item => {
    const start = cumulative;
    const end = cumulative + item.shap_contribution;
    cumulative = end;

    chartData.push({
      name: `${item.feature} = ${item.value}`,
      rawFeature: item.feature,
      displayValue: item.shap_contribution,
      range: [Math.min(start, end), Math.max(start, end)],
      color: item.shap_contribution >= 0 ? '#2563eb' : '#059669', // Blue if increases, Green if decreases
      displayValStr: formatSeconds(item.shap_contribution)
    });
  });

  // 3. Final Prediction
  chartData.push({
    name: 'Final Prediction',
    rawFeature: 'prediction',
    displayValue: predicted_value,
    range: [0, predicted_value],
    color: '#3b82f6', // Bright Blue-500
    displayValStr: format_runtime_human_local(predicted_value)
  });

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const data = payload[0].payload;
      const isSpecial = data.rawFeature === 'base_value' || data.rawFeature === 'prediction';
      return (
        <div className="bg-[#161b27] border border-[#1e2535] p-3 rounded-lg shadow-xl text-xs font-mono">
          <p className="text-textPrimary font-semibold mb-1">{data.name}</p>
          <p className="text-textSecondary">
            {isSpecial ? 'Value: ' : 'Impact: '}
            <span className={isSpecial ? 'text-accentBlue' : data.displayValue >= 0 ? 'text-accentBlue' : 'text-accentGreen'}>
              {data.displayValStr}
            </span>
          </p>
          {!isSpecial && (
            <p className="text-[10px] text-textSecondary mt-1">
              Cumulative: {format_runtime_human_local(data.range[1])}
            </p>
          )}
        </div>
      );
    }
    return null;
  };

  return (
    <div className="bg-surface rounded-xl border border-customBorder p-6 w-full">
      <div className="mb-4">
        <h3 className="text-lg font-bold text-textPrimary">SHAP Local Attribution (Waterfall)</h3>
        <p className="text-xs text-textSecondary">
          Explains how each feature pulls the prediction away from the average baseline runtime (Base Value) to the final prediction.
        </p>
      </div>
      
      <div className="h-[400px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 10, right: 30, left: 40, bottom: 10 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#1e2535" horizontal={true} vertical={false} />
            <XAxis 
              type="number" 
              stroke="#64748b" 
              fontSize={10}
              tickFormatter={(v) => format_runtime_human_local(v)}
              domain={[0, 'dataMax + 100']}
            />
            <YAxis 
              type="category" 
              dataKey="name" 
              stroke="#64748b" 
              fontSize={10} 
              width={140}
              tickLine={false}
            />
            <Tooltip content={<CustomTooltip />} cursor={{ fill: '#161b27', opacity: 0.4 }} />
            <Bar dataKey="range" radius={[0, 4, 4, 0]}>
              {chartData.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={entry.color} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      
      <div className="mt-4 flex items-center justify-between text-xs font-mono text-textSecondary border-t border-customBorder pt-4">
        <div className="flex items-center gap-2">
          <span className="inline-block w-3 h-3 bg-[#475569] rounded-sm"></span>
          <span>Baselines</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="inline-block w-3 h-3 bg-[#2563eb] rounded-sm"></span>
          <span>Increases Runtime (+)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="inline-block w-3 h-3 bg-[#059669] rounded-sm"></span>
          <span>Decreases Runtime (-)</span>
        </div>
      </div>
    </div>
  );
}
