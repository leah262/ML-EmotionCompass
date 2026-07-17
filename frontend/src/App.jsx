/** Compose the dashboard with the session controller and browser sensors. */
import Dashboard from "./components/Dashboard.jsx";
import WebcamStream from "./components/WebcamStream.jsx";
import { useEmotionSession } from "./hooks/useEmotionSession";

export default function App() {
  // Keep all asynchronous session state in one hook. This makes App responsible
  // only for wiring data and callbacks between the dashboard and media capture.
  const session = useEmotionSession();

  return (
    <div className="app-root">
      {/* API and media errors remain visible without replacing the live view. */}
      {session.error && <div className="toast-error">{session.error}</div>}
      <Dashboard
        latestResult={session.latestResult}
        insights={session.insights}
        analytics={session.analytics}
        enabled={session.enabled}
        recommendation={session.recommendation}
        onToggle={session.toggle}
        modelSchema={session.modelSchema}
      >
        {/* Dashboard owns the layout; WebcamStream owns browser media access. */}
        <WebcamStream
          sessionId={session.sessionId}
          enabled={session.enabled}
          onResult={session.handleResult}
          onError={session.setError}
        />
      </Dashboard>
    </div>
  );
}
