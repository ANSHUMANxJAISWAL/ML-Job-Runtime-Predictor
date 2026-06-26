import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

export default function FeatureImportanceBar({ importances = [] }) {
  if (!importances || importances.length === 0) {
    return (
      <div className="flex items-center justify-center h-64 bg-surface rounded-xl border border-customBorder">
        <p className="text-textSecondary text-sm">No global feature importance data available.</p>
      </div>
    );
  }

  // Sort and pick top 10 features for cleaner visualization
  const chartData = [...importances]
    .sort((a, b) => b.mean_abs_shap - a.mean_abs_shap)
    .slice(0, 10);

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const data = payload[0].payload;
      return (
        <div className="bg-[#161b27] border border-[#1e2535] p-2 rounded-lg shadow-xl text-xs font-mono">
          <p className="text-textPrimary font-semibold mb-0.5">{data.feature}</p>
          <p className="text-textSecondary">
            Mean |SHAP|: <span className="text-accentBlue font-bold">{data.mean_abs_shap.toFixed(4)}</span>
          </p>
          <p className="text-[10px] text-textSecondary">Rank: #{data.rank}</p>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="bg-surface rounded-xl border border-customBorder p-6 w-full">
      <div className="mb-4">
        <h3 className="text-lg font-bold text-textPrimary">Global Feature Importance (SHAP)</h3>
        <p className="text-xs text-textSecondary">
          Displays the average impact magnitude of each feature across all workload instances. Higher values indicate stronger runtime influences.
        </p>
      </div>
      
      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 10, right: 30, left: 30, bottom: 10 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#1e2535" horizontal={false} vertical={true} />
            <XAxis 
              type="number" 
              stroke="#64748b" 
              fontSize={10}
              tickLine={false}
            />
            <YAxis 
              type="category" 
              dataKey="feature" 
              stroke="#64748b" 
              fontSize={10} 
              width={140}
              tickLine={false}
            />
            <Tooltip content={<CustomTooltip />} cursor={{ fill: '#161b27', opacity: 0.4 }} />
            <Bar dataKey="mean_abs_shap" fill="#2563eb" radius={[0, 4, 4, 0]}>
              {chartData.map((entry, index) => {
                // Fade colors slightly as importance decreases
                const opacities = [1, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55];
                const opacity = opacities[index] || 0.5;
                return (
                  <Cell 
                    key={`cell-${index}`} 
                    fill="#2563eb" 
                    fillOpacity={opacity}
                  />
                );
              })}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
