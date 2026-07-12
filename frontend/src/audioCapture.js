/** Capture mic PCM and encode as WAV data-URLs the backend can decode. */

const TARGET_SR = 16000;

function writeString(view, offset, str) {
  for (let i = 0; i < str.length; i += 1) view.setUint8(offset + i, str.charCodeAt(i));
}

/** Encode Float32 mono [-1,1] samples as a WAV data URL. */
export function encodeWavDataUrl(float32, sampleRate = TARGET_SR) {
  const numSamples = float32.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(view, 36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return `data:audio/wav;base64,${btoa(binary)}`;
}

/**
 * Start PCM capture from a MediaStream.
 * Returns { stop, takeWavBase64 } where takeWavBase64 drains buffered audio.
 */
export function createPcmCapture(stream, sampleRate = TARGET_SR) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx({ sampleRate });
  const source = ctx.createMediaStreamSource(stream);
  const processor = ctx.createScriptProcessor(4096, 1, 1);
  const silent = ctx.createGain();
  silent.gain.value = 0;

  /** @type {Float32Array[]} */
  let chunks = [];

  processor.onaudioprocess = (event) => {
    const input = event.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(input));
  };

  source.connect(processor);
  processor.connect(silent);
  silent.connect(ctx.destination);

  return {
    context: ctx,
    stop() {
      try {
        processor.disconnect();
        source.disconnect();
        silent.disconnect();
      } catch {
        /* ignore */
      }
      ctx.close().catch(() => {});
      chunks = [];
    },
    takeWavBase64() {
      if (!chunks.length) return null;
      const total = chunks.reduce((n, c) => n + c.length, 0);
      if (total < sampleRate * 0.2) {
        // Keep buffering until we have ~200ms
        return null;
      }
      const merged = new Float32Array(total);
      let off = 0;
      for (const c of chunks) {
        merged.set(c, off);
        off += c.length;
      }
      chunks = [];
      // Keep last ~3s max per request
      const maxSamples = sampleRate * 3;
      const slice =
        merged.length > maxSamples ? merged.subarray(merged.length - maxSamples) : merged;
      return encodeWavDataUrl(slice, ctx.sampleRate || sampleRate);
    },
  };
}
