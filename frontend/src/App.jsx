import { useCallback, useEffect, useRef, useState } from "react";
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
  const [recommendation, setRecommendation] = useState(null);
  const [error, setError] = useState(null);
  const lastTipRef = useRef("");

  const handleResult = useCallback((result) => {
    setLatestResult(result);
    setError(null);

    if (result.recommendation) {
      setRecommendation(result.recommendation);
      if (result.recommendation !== lastTipRef.current) {
        lastTipRef.current = result.recommendation;
        setInsights((prev) =>
          [
            {
              timestamp: Date.now(),
              message: result.recommendation,
              state: result.smoothed_state,
              kind: "recommendation",
            },
            ...prev,
          ].slice(0, 30)
        );
      }
    } else if (result.insight) {
      setInsights((prev) => {
        if (prev[0]?.message === result.insight) return prev;
        return [
          {
            timestamp: Date.now(),
            message: result.insight,
            state: result.smoothed_state,
            kind: "insight",
          },
          ...prev,
        ].slice(0, 30);
      });
    }
  }, []);

  useEffect(() => {
    if (!enabled) return undefined;
    const timer = setInterval(async () => {
      try {
        setAnalytics(await fetchAnalytics(sessionId));
      } catch {
        /* warming up */
      }
    }, 4000);
    return () => clearInterval(timer);
  }, [enabled, sessionId]);

  return (
    <div className="app-root">
      {error && <div className="toast-error">{error}</div>}
      <Dashboard
        latestResult={latestResult}
        insights={insights}
        analytics={analytics}
        enabled={enabled}
        recommendation={recommendation}
        onToggle={() => {
          setEnabled((v) => !v);
          if (enabled) {
            setRecommendation(null);
            setInsights([]);
            setLatestResult(null);
            lastTipRef.current = "";
          }
        }}
        sessionId={sessionId}
      >
        <WebcamStream
          sessionId={sessionId}
          enabled={enabled}
          onResult={handleResult}
          onError={setError}
        />
      </Dashboard>
    </div>
  );
}
