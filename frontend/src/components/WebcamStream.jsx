/** Capture bounded camera/microphone observations and submit one at a time. */
import { useCallback, useEffect, useRef, useState } from "react";
import { processFrame } from "../api/client";
import { createPcmCapture } from "../services/audioCapture";
import VoiceVisualizer, { useMicLevel } from "./VoiceVisualizer";

const CAPTURE_INTERVAL_MS = 2000;
const CAMERA_TIMEOUT_MS = 10000;

function frameToJpegDataUrl(video) {
  // readyState >= 2 guarantees that the element has decoded current frame data.
  // videoWidth protects against a browser returning an empty frame during startup.
  if (!video || video.readyState < 2 || video.videoWidth < 2) {
    return null;
  }
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 480;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) {
    return null;
  }
  // Mirror to match the on-screen preview used for gaze cues.
  context.translate(canvas.width, 0);
  context.scale(-1, 1);
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.85);
}

export default function WebcamStream({ sessionId, onResult, onError, enabled }) {
  // Refs hold mutable browser resources without triggering React renders.
  const videoRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const pcmCaptureRef = useRef(null);
  const inFlightRef = useRef(false);
  const [micStream, setMicStream] = useState(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const micLevel = useMicLevel(micStream, enabled);

  const stopMedia = useCallback(() => {
    // Stop the PCM processor before closing tracks so no late audio callback
    // attempts to write into a disposed session.
    pcmCaptureRef.current?.stop();
    pcmCaptureRef.current = null;
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    mediaStreamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setMicStream(null);
    setCameraReady(false);
    setBusy(false);
    inFlightRef.current = false;
  }, []);

  const startMedia = useCallback(async (isCancelled) => {
    setStatusMessage("Requesting camera and microphone…");
    setCameraReady(false);

    if (!navigator.mediaDevices?.getUserMedia) {
      const message =
        "This browser cannot access the camera. Use Chrome/Edge over http://localhost:5173.";
      setStatusMessage(message);
      onError?.(message);
      return;
    }

    try {
      // Request audio and video together so the browser shows one permission
      // prompt and both signals share the same session lifecycle.
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user",
        },
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
      // getUserMedia can resolve after the component was disabled or unmounted.
      // In that case, immediately release every granted hardware track.
      if (isCancelled()) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      mediaStreamRef.current = stream;
      const videoTrack = stream.getVideoTracks()[0];
      const audioTrack = stream.getAudioTracks()[0];
      if (!videoTrack) {
        throw new Error("No camera track was granted");
      }

      const video = videoRef.current;
      if (!video) {
        throw new Error("Video element is not ready");
      }
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();

      // The PCM encoder only needs the audio track; isolating it avoids carrying
      // a video track through the Web Audio graph.
      const audioOnly = audioTrack ? new MediaStream([audioTrack]) : null;
      setMicStream(audioOnly);
      if (audioOnly) {
        pcmCaptureRef.current = createPcmCapture(audioOnly, 16000);
      }

      setCameraReady(true);
      setStatusMessage("");
      onError?.(null);
    } catch (error) {
      // Always release partially opened resources before mapping browser-specific
      // errors to actionable messages for the user.
      stopMedia();
      const name = error?.name || "Error";
      const detail = error?.message || "Unknown camera error";
      const message =
        name === "NotAllowedError"
          ? "Camera/microphone permission denied. Allow access in the browser address bar, then press Start again."
          : name === "NotFoundError"
            ? "No camera was found on this device."
            : name === "NotReadableError"
              ? "Camera is busy in another app. Close Zoom/Teams/other camera apps and try again."
              : `Could not open camera (${name}): ${detail}`;
      setStatusMessage(message);
      onError?.(message);
    }
  }, [onError, stopMedia]);

  useEffect(() => {
    if (!enabled) {
      stopMedia();
      setStatusMessage("");
      return undefined;
    }

    let cancelled = false;
    startMedia(() => cancelled);

    // A browser may leave a permission request pending indefinitely. Surface a
    // useful message instead of leaving the UI on "Opening camera…" forever.
    const timeoutId = window.setTimeout(() => {
      if (!cancelled && !mediaStreamRef.current) {
        const message =
          "Camera is taking too long. Check browser permissions and that no other app is using the camera.";
        setStatusMessage(message);
        onError?.(message);
      }
    }, CAMERA_TIMEOUT_MS);

    const interval = window.setInterval(async () => {
      // Backpressure is deliberate: never queue a second frame while inference
      // for the previous frame is still running.
      if (cancelled || inFlightRef.current) {
        return;
      }
      const frameBase64 = frameToJpegDataUrl(videoRef.current);
      if (!frameBase64) {
        return;
      }

      inFlightRef.current = true;
      setBusy(true);
      try {
        // Draining the PCM buffer here aligns each audio chunk with the current
        // periodic observation and keeps request bodies bounded.
        const audioBase64 = pcmCaptureRef.current?.takeWavBase64?.() ?? null;
        const result = await processFrame({
          sessionId,
          frameBase64,
          audioBase64,
        });
        if (!cancelled) {
          onResult?.(result);
          onError?.(null);
        }
      } catch (error) {
        if (!cancelled) {
          onError?.(error.message || "Inference request failed");
        }
      } finally {
        inFlightRef.current = false;
        if (!cancelled) {
          setBusy(false);
        }
      }
    }, CAPTURE_INTERVAL_MS);

    return () => {
      // Effect cleanup covers Stop, session changes, and component unmount.
      cancelled = true;
      window.clearTimeout(timeoutId);
      window.clearInterval(interval);
      stopMedia();
    };
  }, [enabled, sessionId, onResult, onError, startMedia, stopMedia]);

  return (
    <div className={`cam ${enabled ? "cam--live" : ""}`}>
      <video
        ref={videoRef}
        className="cam__video"
        autoPlay
        muted
        playsInline
        style={{ transform: "scaleX(-1)" }}
      />

      <div className="cam__fade" />

      <div className="cam__badges">
        <div className={`badge ${enabled ? "badge--rec" : ""}`}>
          <span className="badge__dot" />
          {enabled ? "Recording" : "Camera off"}
        </div>
        {enabled && (
          <div className="badge badge--soft">
            {busy ? "Analyzing…" : cameraReady ? "Watching live" : "Starting…"}
          </div>
        )}
      </div>

      <div className="cam__voice">
        <div className="cam__voice-head">
          <span>{enabled && micStream ? "Mic is on" : "Mic idle"}</span>
          <span className="cam__voice-tip">
            {enabled && micStream
              ? "Speak — bars should move"
              : "Starts with the session"}
          </span>
        </div>
        <VoiceVisualizer level={micLevel} active={enabled && Boolean(micStream)} />
      </div>

      {!enabled && (
        <div className="cam__overlay">
          <h3>Camera and microphone are off</h3>
          <p>
            Press <strong>Start session</strong> to grant access
          </p>
        </div>
      )}

      {enabled && !cameraReady && (
        <div className="cam__overlay">
          <h3>Opening camera…</h3>
          <p>{statusMessage || "Allow access if the browser asks"}</p>
        </div>
      )}
    </div>
  );
}
