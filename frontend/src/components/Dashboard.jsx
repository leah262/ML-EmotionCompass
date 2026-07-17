/** Presentation-aligned dashboard for live state, signals, and session history. */
import {
  FEATURE_COLORS,
  STATE_COLORS as FALLBACK_STATE_COLORS,
  STATE_ICONS,
  STATE_ORDER,
} from "../config/states";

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
  modelSchema,
  children,
}) {
  const palette = modelSchema?.state_colors ?? analytics?.state_colors ?? FALLBACK_STATE_COLORS;
  const descriptions = modelSchema?.state_descriptions ?? analytics?.state_descriptions ?? {};
  const featureNames = modelSchema?.feature_names ?? analytics?.feature_names ?? [];
  const featureLabels = modelSchema?.feature_labels ?? analytics?.feature_labels ?? {};
  const featureSchema = featureNames.map((key, index) => ({
    key,
    label: featureLabels[key] ?? key,
    color: FEATURE_COLORS[index % FEATURE_COLORS.length],
  }));
  const colorForState = (name) => palette[name] ?? FALLBACK_STATE_COLORS[name] ?? "#94a3b8";

  const features = latestResult?.features ?? {};
  const probabilities = latestResult?.probabilities ?? {};
  const state = latestResult?.smoothed_state;
  const moodColor = latestResult?.state_color ?? colorForState(state);
  const hint = descriptions[state] ?? "Press Start to begin";
  const confidence = Math.round((latestResult?.smoothed_confidence ?? 0) * 100);
  const sortedOdds = STATE_ORDER.filter((name) => name in probabilities).map(
    (name) => [name, probabilities[name]]
  );
  const tip = recommendation || latestResult?.recommendation;
  const frameCount = analytics?.total_frames ?? 0;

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
          <span className="logo-mark" aria-hidden>
            <i />
          </span>
          <div>
            <h1>EmotionCompass</h1>
            <p>Real-time multimodal social-state guidance</p>
          </div>
        </div>
        <div className="header__actions">
          <span className={`system-status ${enabled ? "is-live" : ""}`}>
            <i />
            {enabled ? "Live analysis" : "Ready"}
          </span>
          <button
            type="button"
            className={`cta ${enabled ? "cta--stop" : "cta--go"}`}
            onClick={onToggle}
          >
            {enabled ? "Stop session" : "Start session"}
          </button>
        </div>
      </header>

      <section className="hero-grid">
        <div className="camera-wrap">{children}</div>

        <div className="mood" style={{ "--mood": moodColor }}>
          <div className="mood__title-row">
            <p className="mood__eyebrow">Your social cue right now</p>
            <span className="mood__icon" aria-hidden>
              {enabled && state ? STATE_ICONS[state] : "·"}
            </span>
          </div>
          <h2 className="mood__state">
            {enabled ? state || "Calibrating…" : "Not started"}
          </h2>
          <p className="mood__hint">{enabled ? hint : "Camera and mic turn on when you start"}</p>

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
                  style={{ background: colorForState(name) }}
                />
                <span className="odds-name">{name}</span>
                <div className="odds-track">
                  <i
                    style={{
                      width: `${Math.round(prob * 100)}%`,
                      background: colorForState(name),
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
          <p>
            Perception layer · facial blendshapes, gaze, and bounded voice
            prosody.
          </p>
        </div>
        <div className="signals__grid">
          {featureSchema.map((f) => (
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
            <p>Actionable guidance after a cue remains stable.</p>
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
            <p>Smoothed decisions from the current private session.</p>
          </div>
          <div className="chips">
            <div className="chip">
              <strong>{frameCount}</strong>
              <span>frames read</span>
            </div>
            {STATE_ORDER.map((name) => (
              <div key={name} className="chip">
                <strong style={{ color: colorForState(name) }}>
                  {analytics?.state_distribution?.[name] ?? 0}
                </strong>
                <span>{name}</span>
              </div>
            ))}
          </div>
          {latestResult?.errors?.[0] && (
            <p className="alert">{latestResult.errors[0]}</p>
          )}
        </div>
      </section>

      <footer className="footer">
        <span>Perception</span>
        <i>→</i>
        <span>13-feature contract</span>
        <i>→</i>
        <span>MLP decision</span>
        <i>→</i>
        <span>EMA guidance</span>
      </footer>
    </div>
  );
}
