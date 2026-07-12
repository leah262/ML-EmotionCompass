import { useCallback, useEffect, useRef, useState } from "react";
import Webcam from "react-webcam";
import { processFrame } from "../api/client";
import { createPcmCapture } from "../audioCapture";
import VoiceVisualizer, { useMicLevel } from "./VoiceVisualizer";

const CAPTURE_INTERVAL_MS = 2000;
const VIDEO_CONSTRAINTS = {
  width: 640,
  height: 480,
  facingMode: "user",
};

function captureBase64(webcamRef) {
  return webcamRef.current?.getScreenshot({ width: 640, height: 480 }) ?? null;
}

export default function WebcamStream({ sessionId, onResult, onError, enabled }) {
  const webcamRef = useRef(null);
  const micStreamRef = useRef(null);
  const pcmCaptureRef = useRef(null);
  const inFlightRef = useRef(false);
  const [micStream, setMicStream] = useState(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const micLevel = useMicLevel(micStream, enabled);

  const stopMic = useCallback(() => {
    pcmCaptureRef.current?.stop();
    pcmCaptureRef.current = null;
    micStreamRef.current?.getTracks().forEach((t) => t.stop());
    micStreamRef.current = null;
    setMicStream(null);
  }, []);

  const startAudioCapture = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
      micStreamRef.current = stream;
      setMicStream(stream);
      pcmCaptureRef.current = createPcmCapture(stream, 16000);
    } catch {
      console.warn("Microphone unavailable — face-only mode.");
      micStreamRef.current = null;
      setMicStream(null);
    }
  }, []);

  const getLatestAudioBase64 = useCallback(() => {
    return pcmCaptureRef.current?.takeWavBase64?.() ?? null;
  }, []);

  useEffect(() => {
    if (!enabled) {
      stopMic();
      setBusy(false);
      inFlightRef.current = false;
      setCameraReady(false);
      return undefined;
    }

    startAudioCapture();
    const interval = setInterval(async () => {
      if (inFlightRef.current) return; // never stack requests — that freezes the UI
      const frameBase64 = captureBase64(webcamRef);
      if (!frameBase64) return;

      inFlightRef.current = true;
      setBusy(true);
      try {
        const audioBase64 = getLatestAudioBase64();
        const result = await processFrame({ sessionId, frameBase64, audioBase64 });
        onResult?.(result);
      } catch (err) {
        onError?.(err.message || "Inference request failed");
      } finally {
        inFlightRef.current = false;
        setBusy(false);
      }
    }, CAPTURE_INTERVAL_MS);

    return () => {
      clearInterval(interval);
      stopMic();
      setBusy(false);
      inFlightRef.current = false;
    };
  }, [enabled, sessionId, onResult, onError, startAudioCapture, getLatestAudioBase64, stopMic]);

  return (
    <div className={`cam ${enabled ? "cam--live" : ""}`}>
      <Webcam
        ref={webcamRef}
        audio={false}
        mirrored
        screenshotFormat="image/jpeg"
        videoConstraints={VIDEO_CONSTRAINTS}
        onUserMedia={() => setCameraReady(true)}
        className="cam__video"
      />

      <div className="cam__fade" />

      <div className="cam__badges">
        <div className={`badge ${enabled ? "badge--rec" : ""}`}>
          <span className="badge__dot" />
          {enabled ? "Recording" : "Camera ready"}
        </div>
        {enabled && (
          <div className="badge badge--soft">
            {busy ? "Analyzing…" : "Watching live"}
          </div>
        )}
      </div>

      <div className="cam__voice">
        <div className="cam__voice-head">
          <span>{enabled && micStream ? "Mic is on" : "Mic idle"}</span>
          <span className="cam__voice-tip">
            {enabled && micStream ? "Speak — bars should move" : "Starts with the session"}
          </span>
        </div>
        <VoiceVisualizer level={micLevel} active={enabled && Boolean(micStream)} />
      </div>

      {!enabled && (
        <div className="cam__overlay">
          <h3>Your camera preview</h3>
          <p>Press <strong>Start session</strong> to record face + voice</p>
        </div>
      )}

      {enabled && !cameraReady && (
        <div className="cam__overlay">
          <h3>Opening camera…</h3>
          <p>Allow access if the browser asks</p>
        </div>
      )}
    </div>
  );
}
