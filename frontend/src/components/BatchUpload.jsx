import React, { useState, useRef } from 'react';
import { Upload, FileSpreadsheet, Download, RefreshCw, AlertTriangle, CheckCircle } from 'lucide-react';
import { apiClient, format_runtime_human } from '../api/client';

export default function BatchUpload({ modelId }) {
  const [dragActive, setDragActive] = useState(false);
  const [csvFile, setCsvFile] = useState(null);
  const [previewRows, setPreviewRows] = useState([]);
  const [parsedJobs, setParsedJobs] = useState([]);
  const [errorMsg, setErrorMsg] = useState('');
  const [isProcessing, setIsProcessing] = useState(false);
  const [predictions, setPredictions] = useState([]);
  const [summary, setSummary] = useState(null);
  
  const fileInputRef = useRef(null);

  // CSV parsing function
  const parseCSVText = (text) => {
    const lines = text.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
    if (lines.length === 0) return null;
    
    // Headers parsing
    const headers = lines[0].split(',').map(h => h.trim().replace(/^["']|["']$/g, '').toLowerCase());
    
    // Check required headers
    const required = [
      'cpu_request', 'memory_request', 'num_tasks', 'priority', 
      'scheduling_class', 'job_type', 'time_of_day_hour', 'day_of_week'
    ];
    
    const missing = required.filter(col => !headers.includes(col));
    if (missing.length > 0) {
      setErrorMsg(`Missing required CSV headers: ${missing.join(', ')}`);
      return null;
    }
    
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const vals = lines[i].split(',').map(v => v.trim().replace(/^["']|["']$/g, ''));
      if (vals.length < headers.length) continue; // skip corrupted rows
      
      const job = {};
      headers.forEach((h, idx) => {
        const val = vals[idx];
        if ([
          'cpu_request', 'memory_request', 'num_tasks', 'priority', 
          'scheduling_class', 'time_of_day_hour', 'day_of_week'
        ].includes(h)) {
          job[h] = parseFloat(val);
        } else {
          job[h] = val; // job_type string
        }
      });
      rows.push(job);
    }
    return rows;
  };

  const handleFile = (file) => {
    if (!file.name.endsWith('.csv')) {
      setErrorMsg('Invalid file format. Please upload a CSV file.');
      return;
    }
    
    setErrorMsg('');
    setCsvFile(file);
    setPredictions([]);
    setSummary(null);
    
    const reader = new FileReader();
    reader.onload = (e) => {
      const text = e.target.result;
      const jobs = parseCSVText(text);
      if (jobs) {
        setParsedJobs(jobs);
        setPreviewRows(jobs.slice(0, 5));
      }
    };
    reader.readAsText(file);
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileInput = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  };

  const runBatchPredictions = async () => {
    if (parsedJobs.length === 0) return;
    
    setIsProcessing(true);
    setErrorMsg('');
    
    try {
      // Chunk batches if they exceed 500 records
      const chunkedJobs = parsedJobs.slice(0, 500);
      const payload = {
        jobs: chunkedJobs,
        model_id: modelId
      };
      
      const res = await apiClient.predictBatch(payload);
      setPredictions(res.predictions);
      setSummary(res.summary);
    } catch (e) {
      setErrorMsg(e.response?.data?.detail || 'Batch prediction failed.');
    } finally {
      setIsProcessing(false);
    }
  };

  const downloadResults = () => {
    if (predictions.length === 0) return;
    
    // Create headers
    const headers = [
      'cpu_request', 'memory_request', 'num_tasks', 'priority', 
      'scheduling_class', 'job_type', 'time_of_day_hour', 'day_of_week',
      'predicted_runtime_seconds', 'lower_bound_seconds', 'upper_bound_seconds', 'uncertainty_label'
    ];
    
    const csvRows = [headers.join(',')];
    
    predictions.forEach(pred => {
      const row = [
        pred.feature_values.cpu_request,
        pred.feature_values.memory_request,
        pred.feature_values.num_tasks,
        pred.feature_values.priority,
        pred.feature_values.scheduling_class,
        pred.feature_values.job_type,
        pred.feature_values.time_of_day_hour,
        pred.feature_values.day_of_week,
        pred.predicted_runtime_seconds.toFixed(2),
        pred.lower_bound_seconds.toFixed(2),
        pred.upper_bound_seconds.toFixed(2),
        pred.uncertainty_label
      ];
      csvRows.push(row.join(','));
    });
    
    const blob = new Blob([csvRows.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.setAttribute("href", url);
    link.setAttribute("download", `batch_predictions_${modelId}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const triggerUploadInput = () => {
    fileInputRef.current.click();
  };

  const resetForm = () => {
    setCsvFile(null);
    setPreviewRows([]);
    setParsedJobs([]);
    setErrorMsg('');
    setPredictions([]);
    setSummary(null);
  };

  return (
    <div className="bg-surface rounded-xl border border-customBorder p-6 w-full">
      <div className="mb-4">
        <h3 className="text-lg font-bold text-textPrimary">Batch CSV Inference</h3>
        <p className="text-xs text-textSecondary">
          Upload a CSV table of task configurations to calculate bulk predictions. Download outputs as annotated sheets.
        </p>
      </div>

      {/* Drag & Drop Area */}
      {!csvFile && (
        <div
          onDragEnter={handleDrag}
          onDragOver={handleDrag}
          onDragLeave={handleDrag}
          onDrop={handleDrop}
          onClick={triggerUploadInput}
          className={`border-2 border-dashed rounded-xl p-8 flex flex-col items-center justify-center cursor-pointer transition-all ${
            dragActive 
              ? 'border-accentBlue bg-[#161b27]/30' 
              : 'border-customBorder hover:border-accentBlue/70 bg-[#0f1117]/50'
          }`}
        >
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileInput}
            accept=".csv"
            className="hidden"
          />
          <Upload size={32} className="text-textSecondary mb-3" />
          <p className="text-xs text-textPrimary font-semibold mb-1">
            Drag & Drop your CSV file here, or <span className="text-accentBlue hover:underline">browse</span>
          </p>
          <p className="text-[10px] text-textSecondary">Max 500 jobs per upload. Must match required trace column schemas.</p>
        </div>
      )}

      {/* Display errors if any */}
      {errorMsg && (
        <div className="bg-accentRed/10 border border-accentRed/30 rounded-xl p-4 mt-4 flex items-start gap-2.5">
          <AlertTriangle size={16} className="text-accentRed mt-0.5" />
          <div className="text-xs font-mono text-[#f87171]">{errorMsg}</div>
        </div>
      )}

      {/* Preview and Execution */}
      {csvFile && predictions.length === 0 && (
        <div className="mt-4 space-y-4">
          <div className="flex items-center justify-between text-xs border border-customBorder/60 rounded-xl p-3 bg-surfaceElevated">
            <div className="flex items-center gap-2">
              <FileSpreadsheet size={16} className="text-accentBlue" />
              <div>
                <span className="font-semibold text-textPrimary">{csvFile.name}</span>
                <span className="block text-[10px] text-textSecondary font-mono mt-0.5">
                  ({parsedJobs.length} records parsed)
                </span>
              </div>
            </div>
            <button 
              onClick={resetForm}
              className="text-[10px] text-textSecondary hover:text-textPrimary hover:underline"
            >
              Clear
            </button>
          </div>

          {/* Table Preview */}
          <div className="border border-customBorder rounded-xl overflow-hidden">
            <div className="p-3 bg-[#161b27]/50 border-b border-customBorder text-[10px] uppercase font-bold tracking-wider text-textSecondary">
              CSV Sample Rows (First 5)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[10px] font-mono">
                <thead>
                  <tr className="bg-[#161b27] text-textSecondary border-b border-customBorder">
                    <th className="p-2">CPU</th>
                    <th className="p-2">Memory</th>
                    <th className="p-2">Tasks</th>
                    <th className="p-2">Priority</th>
                    <th className="p-2">Class</th>
                    <th className="p-2">Type</th>
                    <th className="p-2">Hour</th>
                    <th className="p-2">Day</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-customBorder">
                  {previewRows.map((row, index) => (
                    <tr key={index} className="hover:bg-surfaceElevated text-textSecondary">
                      <td className="p-2">{row.cpu_request}</td>
                      <td className="p-2">{row.memory_request}</td>
                      <td className="p-2">{row.num_tasks}</td>
                      <td className="p-2">{row.priority}</td>
                      <td className="p-2">{row.scheduling_class}</td>
                      <td className="p-2 font-sans font-semibold text-textPrimary">{row.job_type}</td>
                      <td className="p-2">{row.time_of_day_hour}</td>
                      <td className="p-2">{row.day_of_week}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <button
            onClick={runBatchPredictions}
            disabled={isProcessing}
            className="w-full flex items-center justify-center gap-2 py-3 bg-[#2563eb] hover:bg-[#3b82f6] text-white rounded-lg text-xs font-semibold shadow transition-all"
          >
            {isProcessing ? (
              <>
                <RefreshCw size={14} className="animate-spin" />
                Processing predictions...
              </>
            ) : (
              <>
                <Play size={14} />
                Run predictions for {parsedJobs.length} jobs
              </>
            )}
          </button>
        </div>
      )}

      {/* Predictions Results & Metrics */}
      {summary && predictions.length > 0 && (
        <div className="mt-6 space-y-6">
          {/* Summary Metric Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-[#161b27]/40 border border-customBorder p-4 rounded-xl">
              <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Mean Runtime</span>
              <span className="text-sm font-bold font-mono text-textPrimary">{summary.mean_runtime_human}</span>
            </div>
            
            <div className="bg-[#161b27]/40 border border-customBorder p-4 rounded-xl">
              <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Median Runtime</span>
              <span className="text-sm font-bold font-mono text-textPrimary">{format_runtime_human(summary.median_runtime)}</span>
            </div>

            <div className="bg-[#161b27]/40 border border-customBorder p-4 rounded-xl">
              <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">P95 Runtime</span>
              <span className="text-sm font-bold font-mono text-textPrimary">{format_runtime_human(summary.p95_runtime)}</span>
            </div>

            <div className="bg-[#161b27]/40 border border-customBorder p-4 rounded-xl">
              <span className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Total Cluster Time</span>
              <span className="text-sm font-bold font-mono text-textPrimary">{summary.total_cluster_time_human}</span>
            </div>
          </div>

          {/* Results table */}
          <div className="border border-customBorder rounded-xl overflow-hidden">
            <div className="p-3 bg-[#161b27]/50 border-b border-customBorder flex items-center justify-between text-[10px] uppercase font-bold tracking-wider text-textSecondary">
              <span>Predicted Outputs ({predictions.length} rows)</span>
              <span className="text-accentGreen font-normal font-mono flex items-center gap-1">
                <CheckCircle size={10} /> Finished
              </span>
            </div>
            <div className="overflow-y-auto max-h-60">
              <table className="w-full text-left text-[10px] font-mono">
                <thead className="sticky top-0 bg-[#161b27] border-b border-customBorder text-textSecondary z-10">
                  <tr>
                    <th className="p-2">CPU</th>
                    <th className="p-2">Memory</th>
                    <th className="p-2">Tasks</th>
                    <th className="p-2">Type</th>
                    <th className="p-2">Prediction</th>
                    <th className="p-2">80% Conf. Interval</th>
                    <th className="p-2">Uncertainty</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-customBorder">
                  {predictions.map((pred, index) => {
                    const uncColor = {
                      Low: 'text-accentGreen',
                      Medium: 'text-accentAmber',
                      High: 'text-accentRed',
                    }[pred.uncertainty_label] || 'text-textPrimary';

                    return (
                      <tr key={index} className="hover:bg-surfaceElevated text-textSecondary">
                        <td className="p-2">{pred.feature_values.cpu_request}</td>
                        <td className="p-2">{pred.feature_values.memory_request}</td>
                        <td className="p-2">{pred.feature_values.num_tasks}</td>
                        <td className="p-2 font-sans font-semibold text-textPrimary">{pred.feature_values.job_type}</td>
                        <td className="p-2 text-textPrimary font-bold">{pred.predicted_runtime_human}</td>
                        <td className="p-2">
                          [{format_runtime_human(pred.lower_bound_seconds)} - {format_runtime_human(pred.upper_bound_seconds)}]
                        </td>
                        <td className={`p-2 font-bold ${uncColor}`}>{pred.uncertainty_label}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="flex gap-4">
            <button
              onClick={downloadResults}
              className="flex-1 flex items-center justify-center gap-2 py-3 bg-[#059669] hover:bg-[#10b981] text-white rounded-lg text-xs font-semibold shadow transition-all"
            >
              <Download size={14} />
              Export Predicted Table (CSV)
            </button>
            <button
              onClick={resetForm}
              className="px-4 py-3 bg-[#1e2535] hover:bg-[#2563eb] text-textPrimary hover:text-white rounded-lg text-xs font-semibold transition-all"
            >
              Upload Another
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
