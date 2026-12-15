import React, { useState, useEffect, useRef, useCallback } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { Pin, RefreshCw } from 'lucide-react';
import { apiClient, format_runtime_human } from '../api/client';

export default function WhatIfPanel({ baseJob, basePredictionSeconds, modelId }) {
  // Overridable sliders state
  const [cpu, setCpu] = useState(baseJob?.cpu_request || 4.0);
  const [memory, setMemory] = useState(baseJob?.memory_request || 16.0);
  const [tasks, setTasks] = useState(baseJob?.num_tasks || 50);
  const [priority, setPriority] = useState(baseJob?.priority || 5);
  const [hour, setHour] = useState(baseJob?.time_of_day_hour || 12);
  
  // Real-time prediction state
  const [newPrediction, setNewPrediction] = useState(basePredictionSeconds);
  const [pdpData, setPdpData] = useState([]);
  const [pdpFeature, setPdpFeature] = useState('cpu_request');
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [pinnedScenarios, setPinnedScenarios] = useState([]);
  
  const debounceTimer = useRef(null);

  // Sync state if base job changes
  useEffect(() => {
    if (baseJob) {
      setCpu(baseJob.cpu_request);
      setMemory(baseJob.memory_request);
      setTasks(baseJob.num_tasks);
      setPriority(baseJob.priority);
      setHour(baseJob.time_of_day_hour);
      setNewPrediction(basePredictionSeconds);
    }
  }, [baseJob, basePredictionSeconds]);

  const evaluateScenario = useCallback(async (signal) => {
    setIsEvaluating(true);
    try {
      const payload = {
        base_job: {
          ...baseJob,
          cpu_request: parseFloat(cpu),
          memory_request: parseFloat(memory),
          num_tasks: parseInt(tasks),
          priority: parseInt(priority),
          time_of_day_hour: parseInt(hour)
        },
        variations: [
          {
            feature: "cpu_request",
            values: [parseFloat(cpu)]
          }
        ]
      };
      
      const response = await apiClient.explainWhatIf(payload, modelId, signal);
      if (response && response.original_prediction) {
        // Since original prediction is evaluated based on the base_job passed in,
        // it reflects our altered inputs!
        setNewPrediction(response.original_prediction);
      }
    } catch (e) {
      if (e.code !== 'ERR_CANCELED') console.error("Failed to evaluate what-if scenario:", e);
    } finally {
      setIsEvaluating(false);
    }
  }, [baseJob, cpu, memory, tasks, priority, hour, modelId]);

  const calculatePDP = useCallback(async (signal) => {
    try {
      const activeJob = {
        ...baseJob,
        cpu_request: parseFloat(cpu),
        memory_request: parseFloat(memory),
        num_tasks: parseInt(tasks),
        priority: parseInt(priority),
        time_of_day_hour: parseInt(hour)
      };

      // Generate 10 feature values over the range
      let testValues = [];
      if (pdpFeature === 'cpu_request') {
        testValues = [0.1, 1, 4, 8, 16, 32, 48, 64, 80, 96];
      } else if (pdpFeature === 'memory_request') {
        testValues = [0.1, 4, 8, 16, 32, 64, 128, 256, 384, 512];
      } else if (pdpFeature === 'num_tasks') {
        testValues = [1, 5, 20, 50, 100, 200, 400, 600, 800, 1000];
      } else if (pdpFeature === 'priority') {
        testValues = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
      } else if (pdpFeature === 'time_of_day_hour') {
        testValues = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22];
      }

      const payload = {
        base_job: activeJob,
        variations: [
          {
            feature: pdpFeature,
            values: testValues
          }
        ]
      };

      const response = await apiClient.explainWhatIf(payload, modelId, signal);
      if (response && response.variants) {
        const chartData = response.variants.map(v => ({
          value: v.new_value,
          runtime: v.new_prediction,
          formattedRuntime: format_runtime_human(v.new_prediction)
        }));
        setPdpData(chartData);
      }
    } catch (e) {
      if (e.code !== 'ERR_CANCELED') console.error("Failed to compute Partial Dependence curve:", e);
    }
  }, [baseJob, cpu, memory, tasks, priority, hour, pdpFeature, modelId]);

  // Debounce requests while inputs are changing and cancel stale results.
  useEffect(() => {
    if (!baseJob) return;

    if (debounceTimer.current) clearTimeout(debounceTimer.current);
    const controller = new AbortController();
    debounceTimer.current = setTimeout(() => evaluateScenario(controller.signal), 300);

    return () => {
      clearTimeout(debounceTimer.current);
      controller.abort();
    };
  }, [baseJob, evaluateScenario]);

  useEffect(() => {
    if (!baseJob) return;
    const controller = new AbortController();
    const timer = setTimeout(() => calculatePDP(controller.signal), 300);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [baseJob, calculatePDP]);

  const pinScenario = () => {
    const newPin = {
      id: Date.now(),
      name: `Scenario ${pinnedScenarios.length + 1}`,
      config: { cpu, memory, tasks, priority, hour },
      prediction: newPrediction,
      formattedPrediction: format_runtime_human(newPrediction),
      delta: newPrediction - basePredictionSeconds,
      deltaPercent: ((newPrediction - basePredictionSeconds) / basePredictionSeconds) * 100
    };
    setPinnedScenarios(prev => [newPin, ...prev]);
  };

  const resetSliders = () => {
    if (baseJob) {
      setCpu(baseJob.cpu_request);
      setMemory(baseJob.memory_request);
      setTasks(baseJob.num_tasks);
      setPriority(baseJob.priority);
      setHour(baseJob.time_of_day_hour);
      setNewPrediction(basePredictionSeconds);
    }
  };

  const deltaSeconds = newPrediction - basePredictionSeconds;
  const deltaPercent = (deltaSeconds / Math.max(1, basePredictionSeconds)) * 100;
  const deltaLabel = (deltaSeconds >= 0 ? '+' : '') + format_runtime_human(deltaSeconds);

  return (
    <div className="bg-surface rounded-xl border border-customBorder p-6 w-full">
      <div className="flex items-center justify-between border-b border-customBorder pb-4 mb-6">
        <div>
          <h3 className="text-lg font-bold text-textPrimary">Interactive What-If Playground</h3>
          <p className="text-xs text-textSecondary">
            Simulate parameter adjustments to observe changes in job runtime predictions instantly.
          </p>
        </div>
        <button 
          onClick={resetSliders}
          className="flex items-center gap-1 px-2.5 py-1 text-xs border border-customBorder rounded-md hover:border-accentBlue hover:text-accentBlue transition-colors font-mono"
        >
          <RefreshCw size={12} />
          Reset
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Sliders panel - 5 cols */}
        <div className="lg:col-span-5 space-y-5">
          <h4 className="text-xs uppercase tracking-wider text-textSecondary font-semibold font-mono mb-2">Simulated Job Overrides</h4>
          
          {/* CPU Request */}
          <div>
            <div className="flex justify-between text-xs font-mono mb-1.5">
              <span className="text-textSecondary">CPU Allocation (cores)</span>
              <span className="text-textPrimary font-bold">{cpu} cores</span>
            </div>
            <input
              type="range"
              min="0.1"
              max="96"
              step="0.1"
              value={cpu}
              onChange={(e) => setCpu(e.target.value)}
              className="w-full h-1.5 bg-surfaceElevated rounded-lg appearance-none cursor-pointer accent-accentBlue"
            />
          </div>

          {/* Memory Request */}
          <div>
            <div className="flex justify-between text-xs font-mono mb-1.5">
              <span className="text-textSecondary">Memory Allocation (GB)</span>
              <span className="text-textPrimary font-bold">{memory} GB</span>
            </div>
            <input
              type="range"
              min="0.1"
              max="512"
              step="0.5"
              value={memory}
              onChange={(e) => setMemory(e.target.value)}
              className="w-full h-1.5 bg-surfaceElevated rounded-lg appearance-none cursor-pointer accent-accentBlue"
            />
          </div>

          {/* Tasks count */}
          <div>
            <div className="flex justify-between text-xs font-mono mb-1.5">
              <span className="text-textSecondary">Total Tasks Count</span>
              <span className="text-textPrimary font-bold">{tasks} tasks</span>
            </div>
            <input
              type="range"
              min="1"
              max="10000"
              step="1"
              value={tasks}
              onChange={(e) => setTasks(e.target.value)}
              className="w-full h-1.5 bg-surfaceElevated rounded-lg appearance-none cursor-pointer accent-accentBlue"
            />
          </div>

          {/* Priority */}
          <div>
            <div className="flex justify-between text-xs font-mono mb-1.5">
              <span className="text-textSecondary">Job Priority (0-11)</span>
              <span className="text-textPrimary font-bold">Priority {priority}</span>
            </div>
            <input
              type="range"
              min="0"
              max="11"
              step="1"
              value={priority}
              onChange={(e) => setPriority(e.target.value)}
              className="w-full h-1.5 bg-surfaceElevated rounded-lg appearance-none cursor-pointer accent-accentBlue"
            />
          </div>

          {/* Submission Hour */}
          <div>
            <div className="flex justify-between text-xs font-mono mb-1.5">
              <span className="text-textSecondary">Time of Day (hour)</span>
              <span className="text-textPrimary font-bold">{hour}:00</span>
            </div>
            <input
              type="range"
              min="0"
              max="23"
              step="1"
              value={hour}
              onChange={(e) => setHour(e.target.value)}
              className="w-full h-1.5 bg-surfaceElevated rounded-lg appearance-none cursor-pointer accent-accentBlue"
            />
          </div>

          {/* Predict Comparison Card */}
          <div className="bg-surfaceElevated border border-customBorder p-4 rounded-xl mt-6">
            <div className="flex justify-between items-start mb-2">
              <span className="text-xs text-textSecondary uppercase tracking-wider font-semibold font-mono">Simulation Result</span>
              {isEvaluating && <span className="text-[10px] text-accentBlue animate-pulse font-mono">Evaluating...</span>}
            </div>
            <div className="flex items-baseline gap-2">
              <span className="text-2xl font-bold font-mono text-textPrimary">
                {format_runtime_human(newPrediction)}
              </span>
              <span className={`text-xs font-mono ${deltaSeconds >= 0 ? 'text-[#3b82f6]' : 'text-[#10b981]'}`}>
                ({deltaSeconds >= 0 ? '+' : ''}{deltaPercent.toFixed(1)}%)
              </span>
            </div>
            <p className="text-[11px] text-textSecondary mt-1">
              Delta against original: <span className="font-mono font-semibold">{deltaLabel}</span>
            </p>
            
            <button
              onClick={pinScenario}
              className="mt-4 w-full flex items-center justify-center gap-1.5 py-2 bg-[#1e2535] text-textPrimary hover:bg-[#2563eb] rounded-lg text-xs font-medium transition-all"
            >
              <Pin size={12} />
              Pin Scenario Config
            </button>
          </div>
        </div>

        {/* Partial Dependence Line Chart & Pinned comparisons - 7 cols */}
        <div className="lg:col-span-7 flex flex-col gap-6">
          {/* Line Chart */}
          <div className="bg-surfaceElevated border border-customBorder p-4 rounded-xl">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
              <h4 className="text-xs uppercase tracking-wider text-textSecondary font-semibold font-mono">Partial Dependence Curve</h4>
              <select
                value={pdpFeature}
                onChange={(e) => setPdpFeature(e.target.value)}
                className="bg-surface border border-customBorder rounded-md text-xs px-2 py-1 font-mono text-textPrimary focus:outline-none focus:border-accentBlue"
              >
                <option value="cpu_request">CPU Cores</option>
                <option value="memory_request">Memory (GB)</option>
                <option value="num_tasks">Tasks Count</option>
                <option value="priority">Priority</option>
                <option value="time_of_day_hour">Submission Hour</option>
              </select>
            </div>
            
            <div className="h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={pdpData} margin={{ top: 5, right: 10, left: 10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" horizontal={true} vertical={false} />
                  <XAxis 
                    dataKey="value" 
                    stroke="#64748b" 
                    fontSize={10} 
                    tickLine={false}
                  />
                  <YAxis 
                    stroke="#64748b" 
                    fontSize={10} 
                    tickLine={false}
                    tickFormatter={(v) => format_runtime_human(v)}
                  />
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#161b27', borderColor: '#1e2535' }}
                    labelClassName="text-textSecondary text-[10px] font-mono"
                    itemStyle={{ color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' }}
                    formatter={(val) => [format_runtime_human(val), 'Predicted runtime']}
                  />
                  <Line 
                    type="monotone" 
                    dataKey="runtime" 
                    stroke="#2563eb" 
                    strokeWidth={2} 
                    dot={{ fill: '#2563eb', r: 3 }}
                    activeDot={{ r: 5 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[10px] text-textSecondary mt-2 italic text-center">
              Varying {pdpFeature} while keeping all other parameters constant.
            </p>
          </div>

          {/* Pinned Scenarios Panel */}
          {pinnedScenarios.length > 0 && (
            <div className="border border-customBorder rounded-xl p-4">
              <h4 className="text-xs uppercase tracking-wider text-textSecondary font-semibold font-mono mb-3">Pinned Scenarios</h4>
              <div className="max-h-40 overflow-y-auto space-y-2.5 divide-y divide-customBorder/50">
                {pinnedScenarios.map((pin) => (
                  <div key={pin.id} className="flex items-center justify-between pt-2.5 text-xs">
                    <div>
                      <span className="font-semibold text-textPrimary">{pin.name}</span>
                      <span className="block text-[10px] text-textSecondary font-mono mt-0.5">
                        CPU:{pin.config.cpu} | Mem:{pin.config.memory} | Tasks:{pin.config.tasks} | Priority:{pin.config.priority}
                      </span>
                    </div>
                    <div className="text-right font-mono">
                      <span className="font-semibold text-textPrimary">{pin.formattedPrediction}</span>
                      <span className={`block text-[10px] ${pin.delta >= 0 ? 'text-accentBlue' : 'text-accentGreen'}`}>
                        {pin.delta >= 0 ? '+' : ''}{pin.deltaPercent.toFixed(1)}%
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
