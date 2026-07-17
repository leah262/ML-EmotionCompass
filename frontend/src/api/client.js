/** Authenticated, timeout-bounded client for the FastAPI backend. */
const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");
const API_TOKEN = String(import.meta.env.VITE_API_TOKEN || "");
const parsedTimeout = Number(import.meta.env.VITE_API_TIMEOUT_MS || 15000);
const API_TIMEOUT_MS = Number.isFinite(parsedTimeout) && parsedTimeout > 0 ? parsedTimeout : 15000;

async function fetchJson(path, options = {}) {
  if (API_TOKEN.length < 32) {
    throw new Error(
      "VITE_API_TOKEN is missing. Restart frontend with the same token as backend API_AUTH_TOKEN (see local.env or frontend/.env.development)."
    );
  }
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), API_TIMEOUT_MS);

  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: {
        Authorization: `Bearer ${API_TOKEN}`,
        ...(options.headers || {}),
      },
      signal: controller.signal,
    });
    if (!response.ok) {
      let message = `API request failed (${response.status})`;
      try {
        const body = await response.json();
        if (body?.detail) {
          message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        }
      } catch {
        // Keep the status-based message when the server did not return JSON.
      }
      throw new Error(message);
    }
    return await response.json();
  } catch (error) {
    if (error?.name === "AbortError") {
      throw new Error(`API request timed out after ${API_TIMEOUT_MS} ms`);
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

export async function processFrame({ sessionId, frameBase64, audioBase64 }) {
  return fetchJson("/api/process-frame", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      frame_base64: frameBase64,
      audio_base64: audioBase64 ?? null,
    }),
  });
}

export async function fetchAnalytics(sessionId) {
  const path = sessionId
    ? `/api/analytics?session_id=${encodeURIComponent(sessionId)}`
    : "/api/analytics";
  return fetchJson(path);
}

export async function fetchMeta() {
  return fetchJson("/api/meta");
}
