/** Lightweight microphone-level visualization; no audio leaves this component. */
import { useEffect, useState } from "react";

const BAR_COUNT = 28;

/** Animated mic bars from a 0..1 amplitude level. */
export default function VoiceVisualizer({ level = 0, active = false }) {
  const bars = Array.from({ length: BAR_COUNT }, (_, i) => {
    const wave = Math.sin((i / (BAR_COUNT - 1)) * Math.PI);
    const idle = active ? 0.14 + wave * 0.1 : 0.05;
    return active ? Math.max(idle, level * (0.3 + wave * 0.7)) : idle;
  });

  return (
    <div className={`voice-viz ${active ? "is-live" : ""}`} aria-hidden>
      {bars.map((h, i) => (
        <span
          key={i}
          className="voice-viz__bar"
          style={{
            transform: `scaleY(${Math.min(1, Math.max(0.04, h))})`,
            transitionDelay: `${i * 12}ms`,
          }}
        />
      ))}
    </div>
  );
}

/** Live 0..1 mic level from a MediaStream via Web Audio API. */
export function useMicLevel(stream, enabled) {
  const [level, setLevel] = useState(0);

  useEffect(() => {
    if (!enabled || !stream) {
      setLevel(0);
      return undefined;
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    const source = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.8;
    source.connect(analyser);

    const data = new Uint8Array(analyser.frequencyBinCount);
    let raf = 0;

    const tick = () => {
      analyser.getByteFrequencyData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i += 1) sum += data[i];
      const avg = sum / (data.length * 255);
      setLevel(Math.min(1, avg * 2.4));
      raf = requestAnimationFrame(tick);
    };
    tick();

    return () => {
      cancelAnimationFrame(raf);
      try {
        source.disconnect();
      } catch {
        /* ignore */
      }
      ctx.close().catch(() => {});
      setLevel(0);
    };
  }, [stream, enabled]);

  return level;
}
