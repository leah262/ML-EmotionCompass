import { useCallback, useEffect, useRef, useState } from "react";
import Webcam from "react-webcam";
import { processFrame } from "../api/client";

const CAPTURE_INTERVAL_MS = 1500;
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
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const [isStreaming, setIsStreaming] = useState(false);

  const startAudioCapture = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream, { mimeType: "audio/webm" });
      audioChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) audioChunksRef.current.push(event.data);
      };
      recorder.start(1000);
      mediaRecorderRef.current = recorder;
    } catch (err) {
      onError?.("Microphone access denied or unavailable.");
    }
  }, [onError]);

  const getLatestAudioBase64 = useCallback(async () => {
    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state !== "recording") return null;

    return new Promise((resolve) => {
      const chunks = [...audioChunksRef.current];
      audioChunksRef.current = [];
      if (!chunks.length) {
        resolve(null);
        return;
      }
      const blob = new Blob(chunks, { type: "audio/webm" });
      const reader = new FileReader();
      reader.onloadend = () => resolve(reader.result);
      reader.readAsDataURL(blob);
    });
  }, []);

  useEffect(() => {
    if (!enabled) {
      setIsStreaming(false);
      mediaRecorderRef.current?.stop();
      return undefined;
    }

    setIsStreaming(true);
    startAudioCapture();

    const interval = setInterval(async () => {
      const frameBase64 = captureBase64(webcamRef);
      if (!frameBase64) return;

      try {
        const audioBase64 = await getLatestAudioBase64();
        const result = await processFrame({
          sessionId,
          frameBase64,
          audioBase64,
        });
        onResult?.(result);
      } catch (err) {
        onError?.(err.message || "Inference request failed");
      }
    }, CAPTURE_INTERVAL_MS);

    return () => {
      clearInterval(interval);
      mediaRecorderRef.current?.stop();
      setIsStreaming(false);
    };
  }, [enabled, sessionId, onResult, onError, startAudioCapture, getLatestAudioBase64]);

  return (
    <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-black">
      <Webcam
        ref={webcamRef}
        audio={false}
        mirrored
        screenshotFormat="image/jpeg"
        videoConstraints={VIDEO_CONSTRAINTS}
        className="block h-auto w-full"
      />
      <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-black/60 px-3 py-1 text-xs">
        <span className={`h-2 w-2 rounded-full ${isStreaming ? "bg-emerald-400 animate-pulse" : "bg-slate-500"}`} />
        {isStreaming ? "Live inference" : "Paused"}
      </div>
      {!enabled && (
        <div className="absolute inset-0 flex items-center justify-center bg-black/50 text-sm text-slate-300">
          Start analysis to enable webcam processing
        </div>
      )}
    </div>
  );
}
