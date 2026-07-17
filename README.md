# EmotionCompass

EmotionCompass is a local-first multimodal system that analyzes a webcam frame
and a short microphone window in real time. It combines facial and vocal cues,
classifies the current social-facing state, smooths unstable predictions, and
shows practical guidance in a React dashboard.

The application reports four states:

- **Engaged** — mapped from positive/happy RAVDESS cues
- **Interested** — mapped from surprised/attention-like cues
- **Bored** — mapped from neutral/calm cues
- **Uncomfortable** — mapped from negative-emotion cues

> These labels are RAVDESS-based proxies for a project demonstration. They are
> not clinical diagnoses and do not provide ground truth about a person's
> internal intent.

## Main features

- Live camera and microphone capture in the browser
- MediaPipe facial blendshapes and gaze analysis
- Deterministic PCM voice-prosody extraction
- Shared 13-feature contract for training and inference
- Compact calibrated PyTorch MLP
- Actor-disjoint cross-validation to prevent identity leakage
- Per-session EMA smoothing and coaching recommendations
- Authenticated FastAPI endpoints
- Request, media, queue, and session limits
- SHA-256 verification of runtime model artifacts

## System architecture

```text
React browser client
  └─ JPEG camera frame + mono PCM WAV
       └─ authenticated FastAPI endpoint
            ├─ MediaPipe face perception
            ├─ voice-prosody extraction
            └─ shared 13-feature vector
                 └─ calibrated PyTorch MLP
                      └─ smoothing + recommendations + session analytics
                           └─ live dashboard
```

The model is trained on extracted features, not directly on raw pixels or raw
audio. The same feature builder is used by offline extraction and live
inference to reduce train/serve skew.

## Project structure

```text
ML-EmotionCompass/
├─ backend/
│  ├─ main.py                 # FastAPI entry point
│  ├─ inference_service.py    # Verified model loading and inference flow
│  ├─ perception.py           # Image/audio validation and signal extraction
│  ├─ feature_builder.py      # Shared 13-feature contract
│  ├─ model.py                # PyTorch classifier
│  ├─ sliding_window.py       # Temporal smoothing
│  ├─ recommendations.py      # Stable-state coaching tips
│  ├─ analytics.py            # Bounded session analytics
│  ├─ extract_ravdess.py      # Offline feature extraction
│  ├─ train.py                # Actor-disjoint training and quality gates
│  └─ test_*.py               # Regression tests
├─ frontend/
│  └─ src/
│     ├─ api/                 # Authenticated backend client
│     ├─ components/          # Dashboard and media UI
│     ├─ config/              # State metadata and colors
│     ├─ hooks/               # Session lifecycle
│     └─ services/            # Browser PCM capture
├─ scripts/                   # Optional dataset utilities
├─ docs/                      # Architecture, audit, and submission notes
├─ DB/                        # Local RAVDESS media; ignored by Git
└─ setup.bat                  # Windows setup helper
```

## Requirements

- Windows 10/11
- Python 3.10
- Node.js 20 or newer
- A camera and microphone
- Chrome or Edge

## Installation

From the repository root:

```powershell
.\setup.bat
```

The setup script:

1. creates `backend/venv`
2. installs pinned Python dependencies
3. downloads and verifies the MediaPipe face model
4. installs frontend dependencies
5. creates an ignored `local.env` with a shared random API token

## Running the application

Open two terminals from the repository root.

Terminal 1:

```powershell
backend\run.bat
```

Terminal 2:

```powershell
frontend\run.bat
```

Then open <http://localhost:5173>, select **Start session**, and allow camera
and microphone access.

Both applications must use the same token:

- backend: `API_AUTH_TOKEN`
- frontend: `VITE_API_TOKEN`

Vite reads environment variables only at startup. Restart the frontend after
changing its token.

## Runtime artifacts

The following local files are required to run inference:

```text
backend/affect_model.pth
backend/affect_model.pth.sha256
backend/models/face_landmarker.task
```

They are ignored by Git and must be included separately in a trusted submission
or release package.

The `DB/` directory is not required for normal live inference. Keep it only if
you need to reproduce feature extraction, training, or the real-media smoke
test.

## Dataset and labels

The current checkpoint was trained from RAVDESS media stored under `DB/`.
Feature extraction produced 8,280 frame-level observations from 23 actors.

- development actors: 1–21
- held-out test actors: 23–24
- features: 13 normalized facial and vocal values
- output classes: 4

Label mapping:

```text
neutral / calm                    -> Bored
happy                             -> Engaged
surprised                         -> Interested
sad / angry / fearful / disgust  -> Uncomfortable
```

## Extracting and training

An optional dataset download helper is available:

```powershell
backend\venv\Scripts\python.exe scripts\download_ravdess.py
```

Extract the live-aligned feature dataset:

```powershell
backend\venv\Scripts\python.exe backend\extract_ravdess.py `
  --db DB `
  --audio-root DB\Audio_Speech_Actors_01-24
```

Train and evaluate:

```powershell
backend\venv\Scripts\python.exe backend\train.py
```

Training uses five-fold `StratifiedGroupKFold` with actor as the group. Actors
23–24 remain untouched until final evaluation. A checkpoint is retained only
when all quality gates pass:

- mean CV macro F1 ≥ 0.50
- worst-fold macro F1 ≥ 0.35
- held-out macro F1 ≥ 0.53
- held-out macro recall ≥ 0.55
- every held-out class recall ≥ 0.35

## Verification

Backend tests:

```powershell
backend\venv\Scripts\python.exe -m unittest discover -s backend -p "test_*.py"
```

Authenticated end-to-end smoke test:

```powershell
backend\venv\Scripts\python.exe backend\smoke_api.py
```

Frontend build:

```powershell
cd frontend
npm run build
npm audit --audit-level=high
```

## Security

- Bearer authentication is required for inference, metadata, and analytics.
- Request size is limited before JSON parsing.
- Decoded images have byte and pixel limits.
- Audio accepts bounded mono 16-bit PCM WAV only.
- Inference concurrency and waiting time are bounded.
- Session state uses TTL and LRU limits.
- Analytics is scoped to one UUID session.
- Checkpoint and face-model hashes are verified before use.
- The API binds to `127.0.0.1` by default.

For public deployment, add TLS, a reverse proxy, an identity provider, external
rate limiting, and explicit privacy/retention policies.

## Known limitations

- RAVDESS contains acted studio emotions rather than authentic social-state
  annotations.
- The four product labels are proxy mappings.
- The system analyzes one visible face at a time.
- Gaze estimation depends on camera position and lighting.
- Predictions may not generalize to every speaker, language, or environment.
- The application is a demonstration and not a medical or diagnostic tool.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/PRODUCTION_AUDIT.md`](docs/PRODUCTION_AUDIT.md)
- [`docs/SUBMISSION.md`](docs/SUBMISSION.md)
