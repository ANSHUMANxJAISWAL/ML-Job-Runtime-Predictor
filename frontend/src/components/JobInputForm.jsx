import React, { useState } from 'react';
import { Sparkles, HelpCircle, Shield, Cpu, Layers } from 'lucide-react';
import { useAppStore } from '../store/appStore';

export default function JobInputForm() {
  const { models, selectedModelId, setSelectedModelId, predictJob, predictionLoading } = useAppStore();

  const [cpu, setCpu] = useState(4.0);
  const [memory, setMemory] = useState(16.0);
  const [tasks, setTasks] = useState(50);
  const [priority, setPriority] = useState(5);
  const [schedulingClass, setSchedulingClass] = useState(1);
  const [jobType, setJobType] = useState('batch');
  const [hour, setHour] = useState(12);
  const [day, setDay] = useState(1); // Tuesday

  // Presets mapping
  const presets = {
    large_batch: { cpu: 16.0, memory: 64.0, tasks: 250, priority: 3, schedulingClass: 0, jobType: 'batch', hour: 23, day: 0 },
    light_service: { cpu: 1.0, memory: 4.0, tasks: 3, priority: 8, schedulingClass: 2, jobType: 'service', hour: 9, day: 2 },
    critical_prod: { cpu: 32.0, memory: 128.0, tasks: 120, priority: 11, schedulingClass: 3, jobType: 'production', hour: 10, day: 1 },
    std_training: { cpu: 8.0, memory: 32.0, tasks: 30, priority: 5, schedulingClass: 1, jobType: 'batch', hour: 14, day: 3 },
    etl_process: { cpu: 4.0, memory: 16.0, tasks: 450, priority: 4, schedulingClass: 1, jobType: 'batch', hour: 2, day: 6 }
  };

  const loadPreset = (presetKey) => {
    if (!presetKey) return;
    const p = presets[presetKey];
    setCpu(p.cpu);
    setMemory(p.memory);
    setTasks(p.tasks);
    setPriority(p.priority);
    setSchedulingClass(p.schedulingClass);
    setJobType(p.jobType);
    setHour(p.hour);
    setDay(p.day);
  };

  const generateRandomJob = () => {
    // Generate within typical distributions
    const randomCpu = parseFloat((Math.exp(Math.random() * 2.5 - 1.2)).toFixed(3)); // LogNormal-ish
    const randomMem = parseFloat((Math.exp(Math.random() * 2.8 - 1.4)).toFixed(3)); // LogNormal-ish
    
    setCpu(Math.max(0.001, Math.min(96.0, randomCpu)));
    setMemory(Math.max(0.001, Math.min(512.0, randomMem)));
    setTasks(Math.floor(Math.random() * 150) + 1);
    setPriority(Math.floor(Math.random() * 12));
    setSchedulingClass(Math.random() < 0.4 ? 0 : Math.random() < 0.5 ? 1 : Math.random() < 0.67 ? 2 : 3);
    setJobType(Math.random() < 0.5 ? 'batch' : Math.random() < 0.6 ? 'service' : 'production');
    
    // diurnal hour
    const randomHour = Math.random() < 0.7 ? Math.floor(Math.random() * 10) + 9 : Math.floor(Math.random() * 14);
    setHour(randomHour);
    setDay(Math.floor(Math.random() * 7));
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    predictJob({
      cpu_request: parseFloat(cpu),
      memory_request: parseFloat(memory),
      num_tasks: parseInt(tasks),
      priority: parseInt(priority),
      scheduling_class: parseInt(schedulingClass),
      job_type: jobType,
      time_of_day_hour: parseInt(hour),
      day_of_week: parseInt(day)
    });
  };

  // Form value assessment colors
  const getResourceColor = (val, thresholds) => {
    if (val <= thresholds[0]) return 'bg-[#059669]'; // low
    if (val <= thresholds[1]) return 'bg-[#d97706]'; // med
    return 'bg-[#dc2626]'; // high
  };

  return (
    <form onSubmit={handleSubmit} className="bg-surface rounded-xl border border-customBorder p-6 w-full space-y-6">
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3 border-b border-customBorder pb-4">
        <div>
          <h3 className="text-lg font-bold text-textPrimary">Configure ML Job</h3>
          <p className="text-xs text-textSecondary">Provide resource and scheduling configurations.</p>
        </div>
        <div className="flex gap-2 w-full sm:w-auto">
          <button
            type="button"
            onClick={generateRandomJob}
            className="flex-1 sm:flex-none flex items-center justify-center gap-1.5 px-3 py-1.5 border border-customBorder rounded-lg text-xs font-semibold text-textPrimary hover:border-accentBlue hover:text-accentBlue transition-colors font-mono"
          >
            <Sparkles size={12} />
            Random
          </button>
          
          <select
            onChange={(e) => loadPreset(e.target.value)}
            defaultValue=""
            className="flex-1 sm:flex-none bg-[#161b27] border border-customBorder rounded-lg text-xs px-2 py-1.5 font-sans font-semibold text-textPrimary focus:outline-none focus:border-accentBlue cursor-pointer"
          >
            <option value="" disabled>Presets...</option>
            <option value="large_batch">Large Batch Job</option>
            <option value="light_service">Lightweight Service</option>
            <option value="critical_prod">Critical Production</option>
            <option value="std_training">Model Training</option>
            <option value="etl_process">ETL Data Pipeline</option>
          </select>
        </div>
      </div>

      {/* Model Selection */}
      <div>
        <label className="text-xs text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-2">Predictor Algorithm</label>
        <select
          value={selectedModelId}
          onChange={(e) => setSelectedModelId(e.target.value)}
          className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-3 font-sans font-semibold text-textPrimary focus:outline-none focus:border-accentBlue cursor-pointer"
        >
          <option value="default">
            System Default{models.find(m => m.is_default) ? ` (${models.find(m => m.is_default).name})` : ''}
          </option>
          {models.map(m => (
            <option key={m.id} value={m.id}>
              {m.name} {m.is_default ? '(Default)' : ''}
            </option>
          ))}
        </select>
      </div>

      {/* Resource Allocation */}
      <div className="space-y-4">
        <h4 className="text-xs uppercase tracking-wider text-textSecondary font-bold font-mono border-b border-customBorder/30 pb-1 flex items-center gap-1">
          <Cpu size={12} /> Resource Allocation
        </h4>
        
        {/* CPU Request */}
        <div>
          <div className="flex justify-between text-xs font-mono mb-1.5">
            <span className="flex items-center gap-1 text-textSecondary">
              CPU Request (cores)
              <span className="group relative cursor-pointer text-textSecondary/60 hover:text-textPrimary">
                <HelpCircle size={10} />
                <span className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-1 w-44 bg-surfaceElevated border border-customBorder p-2 rounded-lg text-[10px] text-textSecondary opacity-0 group-hover:opacity-100 transition-opacity font-sans font-normal leading-normal shadow-2xl z-20">
                  Number of virtual CPU cores allocated to run tasks. Max 96.
                </span>
              </span>
            </span>
            <span className="text-textPrimary font-bold flex items-center gap-1.5">
              <span className={`w-1.5 h-1.5 rounded-full ${getResourceColor(cpu, [2, 16])}`} />
              {cpu} cores
            </span>
          </div>
          <input
            type="number"
            min="0.001"
            max="96"
            step="0.1"
            value={cpu}
            onChange={(e) => setCpu(e.target.value)}
            className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-mono text-textPrimary focus:outline-none focus:border-accentBlue"
            required
          />
        </div>

        {/* Memory Request */}
        <div>
          <div className="flex justify-between text-xs font-mono mb-1.5">
            <span className="flex items-center gap-1 text-textSecondary">
              Memory Request (GB)
              <span className="group relative cursor-pointer text-textSecondary/60 hover:text-textPrimary">
                <HelpCircle size={10} />
                <span className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-1 w-44 bg-surfaceElevated border border-customBorder p-2 rounded-lg text-[10px] text-textSecondary opacity-0 group-hover:opacity-100 transition-opacity font-sans font-normal leading-normal shadow-2xl z-20">
                  Total RAM memory requested. Max 512GB.
                </span>
              </span>
            </span>
            <span className="text-textPrimary font-bold flex items-center gap-1.5">
              <span className={`w-1.5 h-1.5 rounded-full ${getResourceColor(memory, [16, 128])}`} />
              {memory} GB
            </span>
          </div>
          <input
            type="number"
            min="0.001"
            max="512"
            step="0.5"
            value={memory}
            onChange={(e) => setMemory(e.target.value)}
            className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-mono text-textPrimary focus:outline-none focus:border-accentBlue"
            required
          />
        </div>

        {/* Tasks count */}
        <div>
          <div className="flex justify-between text-xs font-mono mb-1.5">
            <span className="flex items-center gap-1 text-textSecondary">
              Num Tasks
              <span className="group relative cursor-pointer text-textSecondary/60 hover:text-textPrimary">
                <HelpCircle size={10} />
                <span className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-1 w-44 bg-surfaceElevated border border-customBorder p-2 rounded-lg text-[10px] text-textSecondary opacity-0 group-hover:opacity-100 transition-opacity font-sans font-normal leading-normal shadow-2xl z-20">
                  Total individual sub-tasks mapped to run concurrently. Max 10000.
                </span>
              </span>
            </span>
            <span className="text-textPrimary font-bold flex items-center gap-1.5">
              <span className={`w-1.5 h-1.5 rounded-full ${getResourceColor(tasks, [10, 100])}`} />
              {tasks} tasks
            </span>
          </div>
          <input
            type="number"
            min="1"
            max="10000"
            step="1"
            value={tasks}
            onChange={(e) => setTasks(e.target.value)}
            className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-mono text-textPrimary focus:outline-none focus:border-accentBlue"
            required
          />
        </div>
      </div>

      {/* Job Metadata & Scheduling */}
      <div className="space-y-4">
        <h4 className="text-xs uppercase tracking-wider text-textSecondary font-bold font-mono border-b border-customBorder/30 pb-1 flex items-center gap-1">
          <Layers size={12} /> Metadata & Scheduling
        </h4>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Priority</label>
            <input
              type="number"
              min="0"
              max="11"
              step="1"
              value={priority}
              onChange={(e) => setPriority(e.target.value)}
              className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-mono text-textPrimary focus:outline-none focus:border-accentBlue"
              required
            />
          </div>

          <div>
            <label className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Sched. Class</label>
            <select
              value={schedulingClass}
              onChange={(e) => setSchedulingClass(e.target.value)}
              className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-mono text-textPrimary focus:outline-none focus:border-accentBlue cursor-pointer"
            >
              <option value="0">0 (Preemptible)</option>
              <option value="1">1 (Standard Batch)</option>
              <option value="2">2 (Service Tier)</option>
              <option value="3">3 (Prod Non-Preempt)</option>
            </select>
          </div>
        </div>

        <div>
          <label className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Job Type Category</label>
          <select
            value={jobType}
            onChange={(e) => setJobType(e.target.value)}
            className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-sans font-semibold text-textPrimary focus:outline-none focus:border-accentBlue cursor-pointer"
          >
            <option value="batch">Batch Workload</option>
            <option value="service">Continuous Service</option>
            <option value="production">Critical Production</option>
          </select>
        </div>
      </div>

      {/* Temporal Information */}
      <div className="space-y-4">
        <h4 className="text-xs uppercase tracking-wider text-textSecondary font-bold font-mono border-b border-customBorder/30 pb-1 flex items-center gap-1">
          <Shield size={12} /> Temporal Information
        </h4>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Hour (0-23)</label>
            <input
              type="number"
              min="0"
              max="23"
              step="1"
              value={hour}
              onChange={(e) => setHour(e.target.value)}
              className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-mono text-textPrimary focus:outline-none focus:border-accentBlue"
              required
            />
          </div>

          <div>
            <label className="text-[10px] text-textSecondary uppercase tracking-wider font-semibold font-mono block mb-1">Day of Week</label>
            <select
              value={day}
              onChange={(e) => setDay(e.target.value)}
              className="w-full bg-[#161b27] border border-customBorder rounded-lg text-xs p-2.5 font-sans font-semibold text-textPrimary focus:outline-none focus:border-accentBlue cursor-pointer"
            >
              <option value="0">Monday</option>
              <option value="1">Tuesday</option>
              <option value="2">Wednesday</option>
              <option value="3">Thursday</option>
              <option value="4">Friday</option>
              <option value="5">Saturday</option>
              <option value="6">Sunday</option>
            </select>
          </div>
        </div>
      </div>

      <button
        type="submit"
        disabled={predictionLoading}
        className="w-full py-3 bg-[#2563eb] hover:bg-[#3b82f6] disabled:bg-surfaceElevated disabled:text-textSecondary/50 text-white rounded-lg text-xs font-semibold shadow transition-all flex items-center justify-center gap-2"
      >
        {predictionLoading ? (
          <>
            <Loader2 className="animate-spin" size={14} />
            Calculating Prediction...
          </>
        ) : (
          'Predict Job Runtime'
        )}
      </button>
    </form>
  );
}

function Loader2({ className, size }) {
  return (
    <svg 
      className={`animate-spin ${className}`} 
      xmlns="http://www.w3.org/2000/svg" 
      fill="none" 
      viewBox="0 0 24 24"
      width={size}
      height={size}
    >
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
    </svg>
  );
}
