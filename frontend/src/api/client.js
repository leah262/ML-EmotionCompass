const API_BASE = import.meta.env.VITE_API_URL || "";

export async function processFrame({ sessionId, frameBase64, audioBase64 }) {
  const response = await fetch(`${API_BASE}/api/process-frame`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      frame_base64: frameBase64,
      audio_base64: audioBase64 ?? null,
    }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "Failed to process frame");
  }
  return response.json();
}

export async function fetchAnalytics(sessionId) {
  const url = sessionId
    ? `${API_BASE}/api/analytics?session_id=${encodeURIComponent(sessionId)}`
    : `${API_BASE}/api/analytics`;
  const response = await fetch(url);
  if (!response.ok) throw new Error("Failed to fetch analytics");
  return response.json();
}

export async function fetchMeta() {
  const response = await fetch(`${API_BASE}/api/meta`);
  if (!response.ok) throw new Error("Failed to fetch metadata");
  return response.json();
}
