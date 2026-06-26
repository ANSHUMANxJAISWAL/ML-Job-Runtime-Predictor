import React, { useState } from 'react';
import { Play, Star, ChevronDown, ChevronUp } from 'lucide-react';
import { format_runtime_human } from '../api/client';

export default function ModelComparisonTable({ models = [], onSetDefault, onSelectModel, activeDefaultId }) {
  const [sortKey, setSortKey] = useState('metrics.rmse');
  const [sortOrder, setSortOrder] = useState('asc'); // 'asc' or 'desc'
  const [expandedRows, setExpandedRows] = useState({});

  const toggleRow = (id, e) => {
    e.stopPropagation();
    setExpandedRows(prev => ({ ...prev, [id]: !prev[id] }));
  };

  // Safe nested value extraction
  const getVal = (obj, path) => {
    return path.split('.').reduce((acc, part) => acc && acc[part], obj);
  };

  // Handle sorting
  const handleSort = (key) => {
    if (sortKey === key) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc');
    } else {
      setSortKey(key);
      setSortOrder(['metrics.r2', 'metrics.pct_within_25', 'metrics.improvement_over_baseline'].includes(key) ? 'desc' : 'asc');
    }
  };

  const sortedModels = [...models].sort((a, b) => {
    let aVal = getVal(a, sortKey);
    let bVal = getVal(b, sortKey);

    // Set defaults if undefined
    if (aVal === undefined || aVal === null) aVal = sortOrder === 'asc' ? Infinity : -Infinity;
    if (bVal === undefined || bVal === null) bVal = sortOrder === 'asc' ? Infinity : -Infinity;

    if (aVal < bVal) return sortOrder === 'asc' ? -1 : 1;
    if (aVal > bVal) return sortOrder === 'asc' ? 1 : -1;
    return 0;
  });

  // Calculate best values for highlighting (excluding baseline row from being target of highlights if possible, but let's include it for true comparison)
  const getBestValue = (metricKey) => {
    const validModels = models.filter(m => m.metrics && m.metrics[metricKey] !== undefined);
    if (validModels.length === 0) return null;
    
    const values = validModels.map(m => m.metrics[metricKey]);
    if (['rmse', 'mae', 'mape', 'median_absolute_error', 'training_time_seconds'].includes(metricKey)) {
      return Math.min(...values);
    } else {
      return Math.max(...values);
    }
  };

  const bestValues = {
    rmse: getBestValue('rmse'),
    mae: getBestValue('mae'),
    mape: getBestValue('mape'),
    r2: getBestValue('r2'),
    pct_within_25: getBestValue('pct_within_25'),
    improvement_over_baseline: getBestValue('improvement_over_baseline'),
    training_time_seconds: getBestValue('training_time_seconds'),
  };

  const isBest = (item, key) => {
    if (!item.metrics || item.metrics[key] === undefined) return false;
    return item.metrics[key] === bestValues[key];
  };

  const renderSortIndicator = (key) => {
    if (sortKey !== key) return null;
    return sortOrder === 'asc' ? ' ▴' : ' ▾';
  };

  return (
    <div className="bg-surface rounded-xl border border-customBorder overflow-hidden w-full">
      <div className="p-6 border-b border-customBorder">
        <h3 className="text-lg font-bold text-textPrimary">Model Leaderboard</h3>
        <p className="text-xs text-textSecondary">
          Compare evaluated machine learning algorithms. Click on headers to sort, or click rows to expand bin-specific breakdowns.
        </p>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs font-mono">
          <thead className="bg-[#161b27] border-b border-customBorder text-textSecondary select-none">
            <tr>
              <th className="p-4 font-semibold text-textPrimary">Model</th>
              <th className="p-4 cursor-pointer hover:text-textPrimary" onClick={() => handleSort('metrics.rmse')}>
                RMSE (s){renderSortIndicator('metrics.rmse')}
              </th>
              <th className="p-4 cursor-pointer hover:text-textPrimary" onClick={() => handleSort('metrics.mae')}>
                MAE (s){renderSortIndicator('metrics.mae')}
              </th>
              <th className="p-4 cursor-pointer hover:text-textPrimary" onClick={() => handleSort('metrics.mape')}>
                MAPE (%){renderSortIndicator('metrics.mape')}
              </th>
              <th className="p-4 cursor-pointer hover:text-textPrimary" onClick={() => handleSort('metrics.r2')}>
                R²{renderSortIndicator('metrics.r2')}
              </th>
              <th className="p-4 cursor-pointer hover:text-textPrimary" onClick={() => handleSort('metrics.pct_within_25')}>
                &le; 25% Err{renderSortIndicator('metrics.pct_within_25')}
              </th>
              <th className="p-4 cursor-pointer hover:text-textPrimary" onClick={() => handleSort('metrics.improvement_over_baseline')}>
                Improvement{renderSortIndicator('metrics.improvement_over_baseline')}
              </th>
              <th className="p-4 cursor-pointer hover:text-textPrimary" onClick={() => handleSort('metrics.training_time_seconds')}>
                Train Time{renderSortIndicator('metrics.training_time_seconds')}
              </th>
              <th className="p-4 text-center">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-customBorder">
            {sortedModels.map((m) => {
              const isBaseline = m.type === 'baseline';
              const isDefault = m.id === activeDefaultId;
              const hasMetrics = !!m.metrics;
              const isExpanded = !!expandedRows[m.id];

              return (
                <React.Fragment key={m.id}>
                  {/* Main Row */}
                  <tr 
                    onClick={() => onSelectModel && onSelectModel(m.id)}
                    className={`hover:bg-[#161b27]/40 cursor-pointer transition-colors ${
                      isBaseline ? 'text-textSecondary italic bg-[#161b27]/10' : 'text-textPrimary'
                    }`}
                  >
                    <td className="p-4 font-sans font-semibold flex items-center gap-2">
                      <button 
                        onClick={(e) => toggleRow(m.id, e)}
                        className="p-0.5 hover:bg-surfaceElevated rounded text-textSecondary hover:text-textPrimary"
                      >
                        {isExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                      </button>
                      <div className="flex flex-col">
                        <span className="flex items-center gap-1.5">
                          {m.name}
                          {isDefault && <span className="bg-[#2563eb]/20 text-accentBlue px-1.5 py-0.5 rounded text-[9px] uppercase tracking-wide font-semibold font-mono">Default</span>}
                        </span>
                        <span className="text-[10px] text-textSecondary font-mono font-normal">Trained: {m.trained_at.slice(0,10)}</span>
                      </div>
                    </td>
                    
                    {hasMetrics ? (
                      <>
                        <td className={`p-4 font-mono ${isBest(m, 'rmse') ? 'text-accentGreen font-bold' : ''}`}>
                          {m.metrics.rmse.toFixed(1)}s
                        </td>
                        <td className={`p-4 font-mono ${isBest(m, 'mae') ? 'text-accentGreen font-bold' : ''}`}>
                          {m.metrics.mae.toFixed(1)}s
                        </td>
                        <td className={`p-4 font-mono ${isBest(m, 'mape') ? 'text-accentGreen font-bold' : ''}`}>
                          {m.metrics.mape.toFixed(1)}%
                        </td>
                        <td className={`p-4 font-mono ${isBest(m, 'r2') ? 'text-accentGreen font-bold' : ''}`}>
                          {m.metrics.r2.toFixed(3)}
                        </td>
                        <td className={`p-4 font-mono ${isBest(m, 'pct_within_25') ? 'text-accentGreen font-bold' : ''}`}>
                          {m.metrics.pct_within_25.toFixed(1)}%
                        </td>
                        <td className={`p-4 font-mono ${isBest(m, 'improvement_over_baseline') ? 'text-accentGreen font-bold' : ''}`}>
                          {isBaseline ? '—' : `${m.metrics.improvement_over_baseline.toFixed(1)}%`}
                        </td>
                        <td className={`p-4 font-mono ${isBest(m, 'training_time_seconds') ? 'text-accentGreen font-bold' : ''}`}>
                          {m.metrics.training_time_seconds.toFixed(2)}s
                        </td>
                      </>
                    ) : (
                      <td colSpan={7} className="p-4 text-center text-textSecondary italic">No metrics cached</td>
                    )}

                    <td className="p-4 text-center" onClick={(e) => e.stopPropagation()}>
                      <div className="flex items-center justify-center gap-2">
                        <button
                          onClick={() => onSetDefault(m.id)}
                          disabled={isDefault || isBaseline}
                          title="Set as Default model for predictions"
                          className={`p-1.5 rounded border transition-all ${
                            isDefault || isBaseline
                              ? 'border-transparent text-textSecondary/40 cursor-not-allowed'
                              : 'border-customBorder hover:border-accentBlue text-textSecondary hover:text-accentBlue'
                          }`}
                        >
                          <Star size={14} fill={isDefault ? '#2563eb' : 'none'} />
                        </button>
                      </div>
                    </td>
                  </tr>

                  {/* Expandable Sub-Row */}
                  {isExpanded && hasMetrics && m.metrics.per_bin_rmse && (
                    <tr className="bg-[#0f1117] border-l-2 border-accentBlue">
                      <td colSpan={9} className="p-4">
                        <div className="max-w-xl">
                          <h4 className="text-textPrimary font-sans font-bold text-xs mb-3">RMSE Error Breakdown by Job Scale</h4>
                          <div className="space-y-2.5">
                            {(() => {
                              // Find max value to scale the bars
                              const binValues = Object.values(m.metrics.per_bin_rmse);
                              const maxVal = Math.max(...binValues, 1);
                              return Object.entries(m.metrics.per_bin_rmse).map(([bin, val]) => (
                                <div key={bin} className="flex items-center gap-3">
                                  <span className="w-24 text-[10px] text-textSecondary font-mono">{bin}</span>
                                  <div className="flex-1 bg-surfaceElevated h-4 rounded overflow-hidden relative">
                                    <div 
                                      className="bg-accentBlue h-full rounded transition-all duration-500 ease-out" 
                                      style={{ width: `${(val / maxVal) * 100}%` }}
                                    />
                                    {val === 0 && <span className="absolute inset-0 flex items-center justify-center text-[9px] text-textSecondary/40">No test samples in range</span>}
                                  </div>
                                  <span className="w-16 text-right text-[10px] text-textPrimary font-mono">{val > 0 ? `${val.toFixed(1)}s` : '—'}</span>
                                </div>
                              ));
                            })()}
                          </div>
                        </div>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
