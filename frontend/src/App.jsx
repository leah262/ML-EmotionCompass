import { useCallback, useEffect, useMemo, useState } from "react";
import { fetchAnalytics } from "./api/client";
import Dashboard from "./components/Dashboard.jsx";
import WebcamStream from "./components/WebcamStream.jsx";

function createSessionId() {
  return crypto.randomUUID?.() ?? `session-${Date.now()}`;
}

export default function App() {
  const [sessionId] = useState(createSessionId);
  const [enabled, setEnabled] = useState(false);
  const [latestResult, setLatestResult] = useState(null);
  const [insights, setInsights] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [error, setError] = useState(null);

  const handleResult = useCallback((result) => {
    setLatestResult(result);
    setError(null);
    if (result.insight) {
      setInsights((prev) => [
        {
          timestamp: Date.now(),
          message: result.insight,
          state: result.smoothed_state,
        },
        ...prev,
      ].slice(0, 30));
    }
  }, []);

  const handleError = useCallback((message) => {
    setError(message);
  }, []);

  useEffect(() => {
    if (!enabled) return undefined;
    const timer = setInterval(async () => {
      try {
        const data = await fetchAnalytics(sessionId);
        setAnalytics(data);
      } catch {
        /* backend may still be warming up */
      }
    }, 4000);
    return () => clearInterval(timer);
  }, [enabled, sessionId]);

  const toggle = useMemo(
    () => () => setEnabled((value) => !value),
    []
  );

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-indigo-950">
      {error && (
        <div className="mx-auto max-w-7xl px-6 pt-4">
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        </div>
      )}
      <Dashboard
        latestResult={latestResult}
        insights={insights}
        analytics={analytics}
        enabled={enabled}
        onToggle={toggle}
        sessionId={sessionId}
      >
        <WebcamStream
          sessionId={sessionId}
          enabled={enabled}
          onResult={handleResult}
          onError={handleError}
        />
      </Dashboard>
    </div>
  );
}
