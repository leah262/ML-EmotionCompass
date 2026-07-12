const FEATURES = [
  { key: "happy", label: "Smile", color: "#0d9488" },
  { key: "eye_contact", label: "Eye contact", color: "#0284c7" },
  { key: "sad", label: "Sadness", color: "#6366f1" },
  { key: "audio_stress", label: "Voice stress", color: "#ea580c" },
  { key: "neg_sentiment", label: "Negative tone", color: "#e11d48" },
  { key: "context_trigger", label: "Stress alert", color: "#ca8a04" },
];

const STATE_META = {
  Engaged: { hint: "You look focused and present", color: "#0d9488" },
  Interested: { hint: "You look curious and involved", color: "#0284c7" },
  Bored: { hint: "Attention seems to be drifting", color: "#64748b" },
  Uncomfortable: { hint: "Possible stress or discomfort", color: "#ea580c" },
};

function Signal({ label, value, color }) {
  const pct = Math.round((value ?? 0) * 100);
  return (
    <div className="signal">
      <div className="signal__top">
        <span>{label}</span>
        <strong>{pct}%</strong>
      </div>
      <div className="signal__track">
        <div
          className="signal__fill"
          style={{ width: `${pct}%`, background: color }}
        />
      </div>
    </div>
  );
}

export default function Dashboard({
  latestResult,
  insights,
  analytics,
  enabled,
  onToggle,
  recommendation,
  children,
}) {
  const features = latestResult?.features ?? {};
  const probabilities = latestResult?.probabilities ?? {};
  const state = latestResult?.smoothed_state;
  const meta = STATE_META[state] || { hint: "Press Start to begin", color: "#94a3b8" };
  const confidence = Math.round((latestResult?.smoothed_confidence ?? 0) * 100);
  const sortedOdds = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  const tip = recommendation || latestResult?.recommendation;

  return (
    <div className="page">
      {tip && (
        <div className="reco-banner" role="status">
          <div className="reco-banner__inner">
            <span className="reco-banner__tag">Try this</span>
            <p className="reco-banner__text">{tip}</p>
          </div>
        </div>
      )}

      <header className="header">
        <div className="header__brand">
          <span className="logo-mark" aria-hidden />
          <div>
            <h1>EmotionCompass</h1>
            <p>Sees your face and voice · tells you the social vibe</p>
          </div>
        </div>
        <button
          type="button"
          className={`cta ${enabled ? "cta--stop" : "cta--go"}`}
          onClick={onToggle}
        >
          {enabled ? "Stop session" : "Start session"}
        </button>
      </header>

      <section className="hero-grid">
        <div className="camera-wrap">{children}</div>

        <div className="mood" style={{ "--mood": meta.color }}>
          <p className="mood__eyebrow">Your vibe right now</p>
          <h2 className="mood__state">{enabled ? state || "Reading…" : "Not started"}</h2>
          <p className="mood__hint">{enabled ? meta.hint : "Camera and mic turn on when you start"}</p>

          <div className="mood__meter">
            <div className="mood__meter-bar">
              <i style={{ width: `${enabled ? confidence : 0}%` }} />
            </div>
            <span>{enabled ? `${confidence}% confidence` : "—"}</span>
          </div>

          <div className="mood__odds">
            <p className="section-label">How sure are we?</p>
            {sortedOdds.length === 0 && (
              <p className="empty">Results appear after the first frame.</p>
            )}
            {sortedOdds.map(([name, prob]) => (
              <div key={name} className="odds-line">
                <span
                  className="odds-dot"
                  style={{ background: STATE_META[name]?.color || "#94a3b8" }}
                />
                <span className="odds-name">{name}</span>
                <div className="odds-track">
                  <i
                    style={{
                      width: `${Math.round(prob * 100)}%`,
                      background: STATE_META[name]?.color || "#94a3b8",
                    }}
                  />
                </div>
                <span className="odds-pct">{Math.round(prob * 100)}%</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="signals">
        <div className="section-head">
          <h3>Signals we measure</h3>
          <p>Smile & sadness come from your face. Voice stress needs the mic.</p>
        </div>
        <div className="signals__grid">
          {FEATURES.map((f) => (
            <Signal
              key={f.key}
              label={f.label}
              value={features[f.key]}
              color={f.color}
            />
          ))}
        </div>
      </section>

      <section className="lower">
        <div className="block">
          <div className="section-head">
            <h3>Live notes</h3>
            <p>Tips when a feeling stays strong for several readings.</p>
          </div>
          <div className="notes">
            {!insights.length && (
              <p className="empty">Nothing yet — keep the session running.</p>
            )}
            {insights.slice(0, 6).map((item, i) => (
              <article
                key={`${item.timestamp}-${i}`}
                className={`note ${item.kind === "recommendation" ? "note--reco" : ""}`}
              >
                <p>{item.message}</p>
                <time>
                  {new Date(item.timestamp).toLocaleTimeString()}
                  {item.state ? ` · ${item.state}` : ""}
                </time>
              </article>
            ))}
          </div>
        </div>

        <div className="block">
          <div className="section-head">
            <h3>This session</h3>
            <p>Quick counts while you run.</p>
          </div>
          <div className="chips">
            <div className="chip">
              <strong>{analytics?.total_frames ?? 0}</strong>
              <span>frames read</span>
            </div>
            {Object.entries(analytics?.state_distribution ?? {}).map(([name, count]) => (
              <div key={name} className="chip">
                <strong style={{ color: STATE_META[name]?.color }}>{count}</strong>
                <span>{name}</span>
              </div>
            ))}
          </div>
          {latestResult?.errors?.[0] && (
            <p className="alert">{latestResult.errors[0]}</p>
          )}
        </div>
      </section>
    </div>
  );
}
