import React, { lazy, Suspense, useEffect } from 'react';
import { useAppStore } from './store/appStore';
import { PlayCircle, Compass, HardDrive, BarChart3, Layers } from 'lucide-react';

const PredictPage = lazy(() => import('./pages/PredictPage'));
const ExplainPage = lazy(() => import('./pages/ExplainPage'));
const ModelsPage = lazy(() => import('./pages/ModelsPage'));
const DataPage = lazy(() => import('./pages/DataPage'));

export default function App() {
  const { activeTab, setActiveTab, fetchModels } = useAppStore();

  // Load models on startup
  useEffect(() => {
    fetchModels();
  }, [fetchModels]);

  const tabs = [
    { id: 'predict', label: 'Predictions Workspace', icon: PlayCircle },
    { id: 'explain', label: 'Interpretability Console', icon: Compass },
    { id: 'models', label: 'Models Leaderboard', icon: HardDrive },
    { id: 'data', label: 'Dataset Explorer', icon: BarChart3 },
  ];

  const renderActivePage = () => {
    switch (activeTab) {
      case 'predict':
        return <PredictPage />;
      case 'explain':
        return <ExplainPage />;
      case 'models':
        return <ModelsPage />;
      case 'data':
        return <DataPage />;
      default:
        return <PredictPage />;
    }
  };

  return (
    <div className="min-h-screen bg-darkBg text-textPrimary flex flex-col">
      {/* Top Navigation Bar */}
      <header className="border-b border-customBorder bg-surface/80 backdrop-blur-md sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-2">
            {/* Logo */}
            <div className="w-8 h-8 rounded-lg bg-accentBlue flex items-center justify-center text-white font-bold font-mono text-base shadow shadow-accentBlue/50 select-none">
              &mu;
            </div>
            <div>
              <h1 className="text-xl font-bold font-sans text-textPrimary leading-none">
                ML Job Runtime Predictor
              </h1>
              <span className="text-[9px] text-textSecondary font-mono uppercase tracking-wider block mt-0.5">
                Google Workload Trace Analyzer
              </span>
            </div>
          </div>

          {/* Navigation Controls */}
          <nav className="flex gap-1">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold font-sans transition-all select-none ${
                    isActive
                      ? 'bg-accentBlue/10 text-accentBlue border border-accentBlue/20 shadow-sm shadow-accentBlue/5'
                      : 'text-textSecondary hover:text-textPrimary hover:bg-surfaceElevated/50 border border-transparent'
                  }`}
                >
                  <Icon size={14} className={isActive ? 'text-accentBlue' : 'text-textSecondary'} />
                  <span className="hidden sm:inline">{tab.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-7xl mx-auto w-full px-6 py-8">
        <Suspense fallback={<div className="py-16 text-center text-sm text-textSecondary">Loading workspace…</div>}>
          {renderActivePage()}
        </Suspense>
      </main>

      {/* Footer */}
      <footer className="border-t border-customBorder py-5 bg-surface/35 text-center text-[10px] text-textSecondary font-mono">
        <div className="max-w-7xl mx-auto px-6 flex flex-col sm:flex-row justify-between items-center gap-2">
          <span>Enterprise Machine Learning System &bull; BTech Capstone Prototype</span>
          <span className="flex items-center gap-1 text-[9px] hover:text-textPrimary transition-colors cursor-help">
            <Layers size={10} />
            Joint Table Loader / 15+ Engineered Features / SHAP Explainer
          </span>
        </div>
      </footer>
    </div>
  );
}
