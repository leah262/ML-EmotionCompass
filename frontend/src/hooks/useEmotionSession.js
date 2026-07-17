import { useCallback, useEffect, useRef, useState } from "react";
import { fetchAnalytics, fetchMeta } from "../api/client";

function createSessionId() {
  // Prefer the browser implementation because it produces a standards-compliant
  // UUID without introducing a dependency.
  if (crypto.randomUUID) return crypto.randomUUID();

  // RFC 4122-compatible fallback for older browsers; FastAPI validates UUIDs.
  return "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (digit) =>
    (
      Number(digit) ^
      (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (Number(digit) / 4)))
    ).toString(16)
  );
}

/**
 * Owns API polling and session lifecycle so App remains a composition layer.
 */
export function useEmotionSession() {
  // sessionId is also the backend privacy boundary: analytics requests can only
  // read events associated with this exact identifier.
  const [sessionId, setSessionId] = useState(createSessionId);
  const [enabled, setEnabled] = useState(false);
  const [latestResult, setLatestResult] = useState(null);
  const [insights, setInsights] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [recommendation, setRecommendation] = useState(null);
  const [error, setError] = useState(null);
  const [modelSchema, setModelSchema] = useState(null);
  const lastTipRef = useRef("");

  useEffect(() => {
    // Load the model-owned class and feature schema once. The UI intentionally
    // does not hard-code the runtime feature list.
    fetchMeta()
      .then((schema) => {
        setModelSchema(schema);
        setError(null);
      })
      .catch((requestError) => {
        setError(
          requestError.message ||
            "Could not reach the API. Start the backend on port 8000."
        );
      });
  }, []);

  const handleResult = useCallback((result) => {
    // Replace the current reading immediately; the backend has already applied
    // probability smoothing and cooldown logic.
    setLatestResult(result);
    setError(null);

    const message = result.recommendation || result.insight;
    if (!message) return;

    // Recommendations are persistent banner content. Insights are historical
    // transition notes, but both are stored in one bounded timeline.
    if (result.recommendation) setRecommendation(result.recommendation);
    // Avoid appending the same active recommendation on every two-second frame.
    if (message === lastTipRef.current) return;

    lastTipRef.current = message;
    setInsights((previous) =>
      [
        {
          timestamp: Date.now(),
          message,
          state: result.smoothed_state,
          kind: result.recommendation ? "recommendation" : "insight",
        },
        ...previous,
      ].slice(0, 30)
    );
  }, []);

  useEffect(() => {
    if (!enabled) return undefined;

    const refresh = async () => {
      try {
        setAnalytics(await fetchAnalytics(sessionId));
      } catch (requestError) {
        setError(requestError.message || "Analytics request failed");
      }
    };
    // Fetch immediately so counts do not remain at zero for the first interval.
    refresh();
    // Analytics is less time-sensitive than inference, so a slower poll avoids
    // unnecessary API work while keeping the dashboard responsive.
    const timer = window.setInterval(refresh, 4000);
    return () => window.clearInterval(timer);
  }, [enabled, sessionId]);

  const toggle = useCallback(() => {
    setEnabled((wasEnabled) => {
      if (wasEnabled) {
        // Ending a session creates a new UUID and clears all UI state. This
        // prevents a future session from inheriting history or smoothing context.
        setSessionId(createSessionId());
        setRecommendation(null);
        setInsights([]);
        setLatestResult(null);
        setAnalytics(null);
        setError(null);
        lastTipRef.current = "";
      }
      return !wasEnabled;
    });
  }, []);

  return {
    analytics,
    enabled,
    error,
    handleResult,
    insights,
    latestResult,
    modelSchema,
    recommendation,
    sessionId,
    setError,
    toggle,
  };
}
