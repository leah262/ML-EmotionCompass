# EmotionCompass Architecture

EmotionCompass is a local-first, multimodal web application. It converts a
camera frame and a bounded microphone window into four social-facing proxy
states: `Engaged`, `Interested`, `Bored`, and `Uncomfortable`.

## Runtime flow

```text
Browser sensors
  -> JPEG frame + mono PCM WAV
  -> authenticated FastAPI endpoint
  -> MediaPipe facial analysis + deterministic audio prosody
  -> shared 13-feature contract
  -> calibrated PyTorch MLP
  -> per-session EMA smoothing
  -> dashboard, session counts, and guidance
```

## Directory map

```text
backend/
  main.py                 FastAPI entry point and request boundaries
  inference_service.py    Runtime orchestration and verified model loading
  perception.py           Image/audio decoding and signal extraction
  feature_builder.py      Shared 13-dimensional feature contract
  model.py                Small PyTorch decision model
  sliding_window.py       Stable per-session state smoothing
  recommendations.py      Sustained-state guidance
  analytics.py            Bounded, session-scoped history
  ravdess.py              Dataset parsing and actor split policy
  extract_ravdess.py      Offline feature extraction
  train.py                Actor-disjoint CV, calibration, and quality gate

frontend/src/
  api/                    Authenticated backend client
  components/             Dashboard and media capture UI
  config/                 Presentation-aligned state metadata
  hooks/                  Session lifecycle and polling
  App.jsx                 Application composition
  index.css               Responsive presentation-aligned visual system

docs/
  ARCHITECTURE.md         This technical map
  SUBMISSION.md           Reproducible handoff checklist

scripts/
  download_ravdess.py     Optional Kaggle helper for the local DB tree
```

## Perception contract

The active contract contains 13 normalized values:

- Face: smile, eye widening, brow raise, jaw opening, negative affect,
  facial tension, and camera-facing gaze
- Voice: activity, intensity, pitch, brightness, dynamics, and zero-crossing
  rate

Extraction and live inference both use `feature_builder.py`. This is a required
engineering correction over the earlier six-feature prototype described in
the original presentation: the old context flag was degenerate and the reduced
contract caused class collapse.

## Decision layer

`AffectClassifier` is a compact `13 -> 32 -> 16 -> 4` MLP. Training uses
actor-disjoint `StratifiedGroupKFold`; actors 23–24 are held out for final
evaluation. A checkpoint is saved only if all configured quality gates pass.

The social-facing labels are RAVDESS emotion proxies. They are useful for a
demonstration and coaching interface, but they are not clinical or semantic
ground truth for a person's internal intent.

## Security boundaries

- Bearer authentication on all data endpoints
- Request-body and decoded-media limits
- Mono PCM WAV only, with a bounded live window
- SHA-256 verified model and MediaPipe artifacts
- Bounded inference queue
- TTL/LRU session storage
- Session-scoped analytics
- Localhost binding by default
