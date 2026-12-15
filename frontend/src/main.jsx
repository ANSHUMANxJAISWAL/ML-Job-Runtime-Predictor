import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App.jsx';
import AppErrorBoundary from './components/AppErrorBoundary.jsx';
import './index.css';

// A cached HTML shell can point to chunks removed by a newer deployment. Reload
// once when Vite reports that stale-chunk condition instead of leaving a blank page.
window.addEventListener('vite:preloadError', (event) => {
  event.preventDefault();
  try {
    const recoveryKey = 'ml-runtime-chunk-recovery';
    if (!sessionStorage.getItem(recoveryKey)) {
      sessionStorage.setItem(recoveryKey, '1');
      window.location.reload();
    }
  } catch (error) {
    console.error('Could not recover from a stale frontend chunk:', error);
  }
});

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <AppErrorBoundary>
      <App />
    </AppErrorBoundary>
  </React.StrictMode>
);
