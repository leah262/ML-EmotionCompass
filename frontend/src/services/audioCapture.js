/**
 * Browser PCM capture and WAV encoding.
 *
 * The backend accepts bounded mono 16-bit PCM WAV only. Keeping the encoder in
 * one service prevents media-format drift between UI components.
 */

const TARGET_SAMPLE_RATE = 16_000;
const MIN_CHUNK_SECONDS = 0.2;
const MAX_CHUNK_SECONDS = 3;

function writeAscii(view, offset, value) {
  for (let index = 0; index < value.length; index += 1) {
    view.setUint8(offset + index, value.charCodeAt(index));
  }
}

/** Encode normalized mono Float32 samples as a WAV data URL. */
export function encodeWavDataUrl(samples, sampleRate = TARGET_SAMPLE_RATE) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // Linear PCM.
  view.setUint16(22, 1, true); // Mono.
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, samples.length * 2, true);

  let byteOffset = 44;
  for (const sample of samples) {
    const bounded = Math.max(-1, Math.min(1, sample));
    view.setInt16(
      byteOffset,
      bounded < 0 ? bounded * 0x8000 : bounded * 0x7fff,
      true
    );
    byteOffset += 2;
  }

  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000));
  }
  return `data:audio/wav;base64,${btoa(binary)}`;
}

/**
 * Capture microphone PCM and expose a drain operation for periodic requests.
 */
export function createPcmCapture(stream, sampleRate = TARGET_SAMPLE_RATE) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  const context = new AudioContextClass({ sampleRate });
  const source = context.createMediaStreamSource(stream);
  const processor = context.createScriptProcessor(4096, 1, 1);
  const silentOutput = context.createGain();
  silentOutput.gain.value = 0;

  /** @type {Float32Array[]} */
  let chunks = [];

  processor.onaudioprocess = (event) => {
    chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
  };

  // ScriptProcessor requires an output connection to continue receiving data.
  source.connect(processor);
  processor.connect(silentOutput);
  silentOutput.connect(context.destination);

  return {
    stop() {
      processor.disconnect();
      source.disconnect();
      silentOutput.disconnect();
      context.close().catch(() => {});
      chunks = [];
    },
    takeWavBase64() {
      const totalSamples = chunks.reduce(
        (total, chunk) => total + chunk.length,
        0
      );
      if (totalSamples < sampleRate * MIN_CHUNK_SECONDS) return null;

      const merged = new Float32Array(totalSamples);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.length;
      }
      chunks = [];

      const maxSamples = sampleRate * MAX_CHUNK_SECONDS;
      const bounded =
        merged.length > maxSamples
          ? merged.subarray(merged.length - maxSamples)
          : merged;
      return encodeWavDataUrl(bounded, context.sampleRate || sampleRate);
    },
  };
}
