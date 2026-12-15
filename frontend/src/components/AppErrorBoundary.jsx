import React from 'react';

/** Keeps a page or lazy-chunk render failure from leaving the app as a blank screen. */
export default class AppErrorBoundary extends React.Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, errorInfo) {
    console.error('Application render failed:', error, errorInfo);
  }

  handleRetry = () => {
    this.setState({ error: null });
  };

  handleReload = () => {
    try {
      sessionStorage.removeItem('ml-runtime-chunk-recovery');
    } catch (error) {
      console.error('Could not clear frontend recovery state:', error);
    }
    window.location.reload();
  };

  render() {
    if (!this.state.error) return this.props.children;

    return (
      <main role="alert" className="min-h-screen bg-darkBg text-textPrimary flex items-center justify-center p-6">
        <section className="w-full max-w-xl rounded-xl border border-accentRed/30 bg-surface p-6 shadow-xl">
          <p className="font-mono text-xs uppercase tracking-widest text-[#f87171]">Application error</p>
          <h1 className="mt-2 text-xl font-semibold">This view could not be loaded.</h1>
          <p className="mt-2 text-sm text-textSecondary">
            Reload the page to retry. If the problem continues, share the technical detail below with the app maintainer.
          </p>
          <pre className="mt-4 max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-customBorder bg-[#07090f] p-3 font-mono text-xs text-textSecondary">
            {this.state.error?.message || String(this.state.error)}
          </pre>
          <div className="mt-4 flex gap-3">
            <button
              type="button"
              onClick={this.handleReload}
              className="rounded-lg bg-accentBlue px-4 py-2 text-sm font-semibold text-white hover:brightness-110"
            >
              Reload app
            </button>
            <button
              type="button"
              onClick={this.handleRetry}
              className="rounded-lg border border-customBorder px-4 py-2 text-sm font-semibold hover:bg-surfaceElevated/50"
            >
              Retry view
            </button>
          </div>
        </section>
      </main>
    );
  }
}
