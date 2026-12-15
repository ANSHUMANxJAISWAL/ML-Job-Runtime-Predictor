import React, { useState, useEffect } from 'react';
import { useAppStore } from '../store/appStore';
import { apiClient } from '../api/client';
import BatchUpload from '../components/BatchUpload';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { Database, FileText, BarChart3, GitCommit, Loader2 } from 'lucide-react';

const formatNumber = (value, digits = 0) => {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : '—';
};

export default function DataPage() {
  const { 
    datasetStats, 
    datasetSample, 
    datasetLoading, 
    datasetError,
    fetchDatasetInfo,
    selectedModelId 
  } = useAppStore();

  const [uploadStatus, setUploadStatus] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [dataMode, setDataMode] = useState('synthetic'); // 'synthetic' or 'real'

  useEffect(() => {
    fetchDatasetInfo(dataMode);
  }, [dataMode, fetchDatasetInfo]);

  const handleCustomUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    if (file.size > 10 * 1024 * 1024) {
      setUploadStatus({ type: 'error', message: 'Dataset CSV files must be 10 MB or smaller.' });
      e.target.value = null;
      return;
    }

    setIsUploading(true);
    setUploadStatus(null);
    
    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await apiClient.uploadDataset(formData);
      setUploadStatus({
        type: 'success',
        message: response.message
      });
      // Toggle mode to real automatically to see uploaded stats!
      setDataMode('real');
    } catch (err) {
      setUploadStatus({
        type: 'error',
        message: err.response?.data?.detail || "Upload failed."
      });
    } finally {
      setIsUploading(false);
      // Reset input
      e.target.value = null;
    }
  };

  const getHeatmapColor = (corr) => {
    // corr is -1 to 1. Map to background opacity
    if (corr >= 0) {
      return {
        bg: `rgba(37, 99, 235, ${corr})`, // blue positive
        text: corr > 0.4 ? 'text-white' : 'text-textPrimary'
      };
    } else {
      return {
        bg: `rgba(220, 38, 38, ${Math.abs(corr)})`, // red negative
        text: Math.abs(corr) > 0.4 ? 'text-white' : 'text-textPrimary'
      };
    }
  };

  const correlationFeatures = ['cpu_request', 'memory_request', 'num_tasks', 'priority', 'actual_runtime'];
  const labelsMap = {
    cpu_request: 'CPU Req',
    memory_request: 'Mem Req',
    num_tasks: 'Tasks Count',
    priority: 'Priority',
    actual_runtime: 'Runtime'
  };

  const getCorrelationValue = (fA, fB) => {
    if (!datasetStats || !datasetStats.correlations) return 0.0;
    const pair = datasetStats.correlations.find(
      c => (c.feature_a === fA && c.feature_b === fB) || (c.feature_a === fB && c.feature_b === fA)
    );
    return pair ? pair.correlation : 0.0;
  };

  return (
    <div className="space-y-6 animate-page-entry">
      {/* Header with Mode Toggle and Directory Upload */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 bg-surface rounded-xl border border-customBorder p-5">
        <div>
          <h2 className="text-xl font-bold text-textPrimary flex items-center gap-2">
            <Database size={18} className="text-accentBlue" />
            Dataset Explorer
          </h2>
          <p className="text-xs text-textSecondary">
            Inspect workload trace profiles, Pearson correlation coefficients, and launch CSV batch predictions.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 w-full md:w-auto">
          {/* Mode Switcher */}
          <div className="flex bg-[#161b27] p-1 rounded-lg border border-customBorder">
            <button
              onClick={() => setDataMode('synthetic')}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
                dataMode === 'synthetic'
                  ? 'bg-accentBlue text-white'
                  : 'text-textSecondary hover:text-textPrimary'
              }`}
            >
              Synthetic fallback
            </button>
            <button
              onClick={() => setDataMode('real')}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
                dataMode === 'real'
                  ? 'bg-accentBlue text-white'
                  : 'text-textSecondary hover:text-textPrimary'
              }`}
            >
              Real trace (Google)
            </button>
          </div>

          {/* Upload raw trigger */}
          <div className="relative">
            <input
              type="file"
              id="raw-dataset-uploader"
              onChange={handleCustomUpload}
              accept=".csv"
              className="hidden"
            />
            <label
              htmlFor="raw-dataset-uploader"
              className="flex items-center gap-1.5 px-3 py-2 bg-[#1e2535] hover:bg-accentBlue text-textPrimary hover:text-white rounded-lg text-xs font-semibold cursor-pointer transition-all border border-customBorder/50 font-sans"
            >
              {isUploading ? <Loader2 size={12} className="animate-spin" /> : <GitCommit size={12} />}
              Upload trace log (.csv)
            </label>
          </div>
        </div>
      </div>

      {uploadStatus && (
        <div className={`p-4 rounded-xl border text-xs font-mono flex items-center justify-between ${
          uploadStatus.type === 'success' 
            ? 'bg-[#10b981]/5 border-[#10b981]/25 text-[#10b981]' 
            : 'bg-accentRed/5 border-accentRed/25 text-[#f87171]'
        }`}>
          <span>{uploadStatus.message}</span>
          <button onClick={() => setUploadStatus(null)} className="text-[10px] text-textSecondary hover:text-textPrimary hover:underline">Dismiss</button>
        </div>
      )}

      {datasetError && !datasetLoading ? (
        <div role="alert" className="rounded-xl border border-accentRed/30 bg-accentRed/10 p-5 text-sm text-[#f87171]">
          <p>{datasetError}</p>
          <button
            type="button"
            onClick={() => fetchDatasetInfo(dataMode)}
            className="mt-3 rounded-lg border border-accentRed/40 px-3 py-1.5 text-xs font-semibold hover:bg-accentRed/10"
          >
            Retry
          </button>
        </div>
      ) : datasetLoading || !datasetStats ? (
        <div className="flex flex-col items-center justify-center h-80 bg-surface rounded-xl border border-customBorder">
          <Loader2 className="animate-spin text-accentBlue mb-3" size={24} />
          <p className="text-xs text-textSecondary">Loading dataset profiles statistics...</p>
        </div>
      ) : (
        <div className="space-y-6">
          {/* Stats Cards & Correlation Heatmap */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Stats Cards & Histogram - 7 cols */}
            <div className="lg:col-span-7 space-y-6">
              {/* Distributions Metrics */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div className="bg-surface border border-customBorder p-4 rounded-xl">
                  <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Total Logs Count</span>
                  <span className="text-lg font-bold font-mono text-textPrimary">{datasetStats.total_records.toLocaleString()}</span>
                </div>
                <div className="bg-surface border border-customBorder p-4 rounded-xl">
                  <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Avg CPU Cores</span>
                  <span className="text-lg font-bold font-mono text-textPrimary">{formatNumber(datasetStats.stats.cpu_request?.mean, 2)}</span>
                </div>
                <div className="bg-surface border border-customBorder p-4 rounded-xl">
                  <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Avg Memory</span>
                  <span className="text-lg font-bold font-mono text-textPrimary">{formatNumber(datasetStats.stats.memory_request?.mean, 1)} GB</span>
                </div>
                <div className="bg-surface border border-customBorder p-4 rounded-xl">
                  <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Avg Tasks Count</span>
                  <span className="text-lg font-bold font-mono text-textPrimary">{formatNumber(datasetStats.stats.num_tasks?.mean)}</span>
                </div>
              </div>

              {/* Runtime distribution histogram */}
              <div className="bg-surface border border-customBorder p-6 rounded-xl">
                <div className="mb-4">
                  <h3 className="text-md font-bold text-textPrimary flex items-center gap-1.5">
                    <BarChart3 size={15} className="text-accentBlue" />
                    Runtime Frequency Distribution
                  </h3>
                  <p className="text-[11px] text-textSecondary">Log-scale grouped runtime frequencies. Highlights right-skewed diurnal bounds.</p>
                </div>
                
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={datasetStats.runtime_histogram} margin={{ top: 5, right: 10, left: -25, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" horizontal={true} vertical={false} />
                      <XAxis dataKey="bin_label" stroke="#64748b" fontSize={9} tickLine={false} />
                      <YAxis stroke="#64748b" fontSize={9} tickLine={false} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#161b27', borderColor: '#1e2535', fontSize: 10 }}
                        labelClassName="text-textSecondary font-mono font-bold"
                        itemStyle={{ color: '#2563eb', fontFamily: 'monospace' }}
                        formatter={(val) => [val, 'Jobs count']}
                      />
                      <Bar dataKey="count" fill="#2563eb" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Pearson correlation heatmap - 5 cols */}
            <div className="lg:col-span-5 bg-surface border border-customBorder p-6 rounded-xl">
              <div className="mb-6">
                <h3 className="text-md font-bold text-textPrimary">Pearson Correlation Grid</h3>
                <p className="text-[11px] text-textSecondary">Measures linear association between core resource metrics and runtimes.</p>
              </div>

              <div className="flex flex-col">
                {/* Heatmap Grid */}
                <div className="grid grid-cols-6 gap-1.5 text-center">
                  {/* Empty top-left cell */}
                  <div></div>
                  
                  {/* X labels */}
                  {correlationFeatures.map(col => (
                    <div key={col} className="text-[9px] font-semibold text-textSecondary font-mono flex items-center justify-center h-8 select-none">
                      {labelsMap[col]}
                    </div>
                  ))}

                  {/* Rows */}
                  {correlationFeatures.map(rowFeat => (
                    <React.Fragment key={rowFeat}>
                      {/* Y label */}
                      <div className="text-[9px] font-semibold text-textSecondary font-mono flex items-center justify-start h-10 pr-2 select-none text-left truncate">
                        {labelsMap[rowFeat]}
                      </div>
                      
                      {/* Cells */}
                      {correlationFeatures.map(colFeat => {
                        const val = getCorrelationValue(rowFeat, colFeat);
                        const style = getHeatmapColor(val);
                        return (
                          <div
                            key={`${rowFeat}-${colFeat}`}
                            style={{ backgroundColor: style.bg }}
                            className={`h-10 rounded-md border border-customBorder/30 flex items-center justify-center font-mono text-[10px] font-bold ${style.text} transition-all duration-300 hover:scale-[1.08] cursor-help`}
                            title={`${rowFeat} ↔ ${colFeat}: ${formatNumber(val, 4)}`}
                          >
                            {formatNumber(val, 2)}
                          </div>
                        );
                      })}
                    </React.Fragment>
                  ))}
                </div>
                
                {/* Legend indicator */}
                <div className="mt-5 flex justify-between text-[9px] font-mono text-textSecondary border-t border-customBorder/40 pt-3">
                  <span className="text-[#dc2626] font-bold">-1.00 (Inverse Correlation)</span>
                  <span className="text-[#64748b]">0.00 (Neutral)</span>
                  <span className="text-[#2563eb] font-bold">+1.00 (Direct Correlation)</span>
                </div>
              </div>
            </div>
          </div>

          {/* Batch upload section */}
          <div>
            <BatchUpload modelId={selectedModelId} />
          </div>

          {/* Dataset sample rows (20 rows table) */}
          <div className="bg-surface rounded-xl border border-customBorder p-6 w-full">
            <div className="mb-4">
              <h3 className="text-lg font-bold text-textPrimary flex items-center gap-1.5">
                <FileText size={16} className="text-accentBlue" />
                Raw Database Sample (First 20 Logs)
              </h3>
              <p className="text-xs text-textSecondary">Preview actual trace attributes loaded from system database stores.</p>
            </div>

            <div className="border border-customBorder rounded-xl overflow-hidden">
              <div className="overflow-x-auto max-h-80">
                <table className="w-full text-left text-[10px] font-mono">
                  <thead className="sticky top-0 bg-[#161b27] border-b border-customBorder text-textSecondary z-10">
                    <tr>
                      <th className="p-3">Index</th>
                      <th className="p-3">CPU Cores</th>
                      <th className="p-3">Memory (GB)</th>
                      <th className="p-3">Tasks</th>
                      <th className="p-3">Priority</th>
                      <th className="p-3">Class</th>
                      <th className="p-3">Type</th>
                      <th className="p-3">Hour</th>
                      <th className="p-3">Day</th>
                      <th className="p-3">Runtime (s)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-customBorder">
                    {datasetSample.map((row, index) => (
                      <tr key={index} className="hover:bg-[#161b27]/30 text-textSecondary">
                        <td className="p-3 font-semibold text-textPrimary">#{index + 1}</td>
                        <td className="p-3">{formatNumber(row.cpu_request, 3)}</td>
                        <td className="p-3">{formatNumber(row.memory_request, 3)}</td>
                        <td className="p-3">{row.num_tasks}</td>
                        <td className="p-3">{row.priority}</td>
                        <td className="p-3">{row.scheduling_class}</td>
                        <td className="p-3 font-sans font-semibold text-textPrimary uppercase tracking-wide text-[9px]">{row.job_type}</td>
                        <td className="p-3">{row.time_of_day_hour}:00</td>
                        <td className="p-3">{['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][Number(row.day_of_week)] ?? '—'}</td>
                        <td className="p-3 text-textPrimary font-bold">{formatNumber(row.actual_runtime, 1)}s</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
