const FEATURE_LABELS = {
  happy: "Face Happy",
  sad: "Face Sad",
  eye_contact: "Eye Contact",
  audio_stress: "Stress Level",
  neg_sentiment: "Negative Sentiment",
  context_trigger: "Context Trigger",
};

const FEATURE_COLORS = {
  happy: "bg-emerald-400",
  sad: "bg-blue-400",
  eye_contact: "bg-cyan-400",
  audio_stress: "bg-orange-400",
  neg_sentiment: "bg-rose-400",
  context_trigger: "bg-violet-400",
};

function MetricBar({ label, value, colorClass }) {
  const pct = Math.round((value ?? 0) * 100);
  return (
    <div>
      <div className="mb-1 flex justify-between text-sm">
        <span className="text-slate-300">{label}</span>
        <span className="font-medium">{pct}%</span>
      </div>
      <div className="metric-bar">
        <div className={`metric-fill ${colorClass}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function StateBadge({ state, color, confidence, cooldownActive }) {
  return (
    <div
      className="glass flex flex-col items-center justify-center p-8 text-center"
      style={{ borderColor: `${color}55`, boxShadow: `0 0 40px ${color}33` }}
    >
      <p className="mb-2 text-sm uppercase tracking-[0.2em] text-slate-400">Social State</p>
      <p className="text-4xl font-bold" style={{ color }}>
        {state || "—"}
      </p>
      <p className="mt-3 text-slate-300">
        Confidence: {Math.round((confidence ?? 0) * 100)}%
      </p>
      {cooldownActive && (
        <p className="mt-2 text-xs text-amber-300">Cooldown active — stabilizing state</p>
      )}
    </div>
  );
}

export default function Dashboard({
  latestResult,
  insights,
  analytics,
  enabled,
  onToggle,
  sessionId,
  children,
}) {
  const features = latestResult?.features ?? {};
  const probabilities = latestResult?.probabilities ?? {};

  return (
    <div className="mx-auto grid max-w-7xl gap-6 p-6 lg:grid-cols-12">
      <header className="glass lg:col-span-12 flex flex-wrap items-center justify-between gap-4 p-5">
        <div>
          <h1 className="text-2xl font-bold">Multimodal Social Understanding</h1>
          <p className="text-sm text-slate-400">Real-time Face · Audio · Text analysis</p>
        </div>
        <div className="flex items-center gap-3">
          <span className="text-xs text-slate-500">Session: {sessionId.slice(0, 8)}…</span>
          <button
            type="button"
            onClick={onToggle}
            className={`rounded-xl px-5 py-2 text-sm font-semibold transition ${
              enabled
                ? "bg-rose-500 hover:bg-rose-400"
                : "bg-emerald-500 hover:bg-emerald-400"
            }`}
          >
            {enabled ? "Stop Analysis" : "Start Analysis"}
          </button>
        </div>
      </header>

      <section className="glass lg:col-span-7 p-4">{children}</section>

      <section className="lg:col-span-5 grid gap-4">
        <StateBadge
          state={latestResult?.smoothed_state}
          color={latestResult?.state_color || "#64748b"}
          confidence={latestResult?.smoothed_confidence}
          cooldownActive={latestResult?.cooldown_active}
        />

        <div className="glass p-5">
          <h2 className="mb-4 text-lg font-semibold">Feature Metrics</h2>
          <div className="space-y-4">
            {Object.entries(FEATURE_LABELS).map(([key, label]) => (
              <MetricBar
                key={key}
                label={label}
                value={features[key]}
                colorClass={FEATURE_COLORS[key]}
              />
            ))}
          </div>
        </div>

        <div className="glass p-5">
          <h2 className="mb-3 text-lg font-semibold">Class Probabilities</h2>
          <div className="grid grid-cols-2 gap-2 text-sm">
            {Object.entries(probabilities).map(([state, prob]) => (
              <div key={state} className="rounded-lg bg-white/5 px-3 py-2">
                <span className="text-slate-400">{state}</span>
                <span className="float-right font-medium">{Math.round(prob * 100)}%</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="glass lg:col-span-7 p-5">
        <h2 className="mb-4 text-lg font-semibold">Insights Log</h2>
        <div className="max-h-72 space-y-2 overflow-y-auto">
          {insights.length === 0 && (
            <p className="text-sm text-slate-500">Insights will appear as states change.</p>
          )}
          {insights.map((item, idx) => (
            <div key={`${item.timestamp}-${idx}`} className="rounded-xl bg-white/5 px-4 py-3 text-sm">
              <p className="text-slate-200">{item.message}</p>
              <p className="mt-1 text-xs text-slate-500">
                {new Date(item.timestamp).toLocaleTimeString()} · {item.state}
              </p>
            </div>
          ))}
        </div>
      </section>

      <section className="glass lg:col-span-5 p-5">
        <h2 className="mb-4 text-lg font-semibold">Session Analytics</h2>
        <div className="grid grid-cols-2 gap-3 text-sm">
          <div className="rounded-xl bg-white/5 p-3">
            <p className="text-slate-400">Frames processed</p>
            <p className="text-2xl font-bold">{analytics?.total_frames ?? 0}</p>
          </div>
          {Object.entries(analytics?.state_distribution ?? {}).map(([state, count]) => (
            <div key={state} className="rounded-xl bg-white/5 p-3">
              <p className="text-slate-400">{state}</p>
              <p className="text-xl font-bold">{count}</p>
            </div>
          ))}
        </div>
        {latestResult?.errors?.length > 0 && (
          <div className="mt-4 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-sm text-amber-200">
            {latestResult.errors.join(" ")}
          </div>
        )}
      </section>
    </div>
  );
}
