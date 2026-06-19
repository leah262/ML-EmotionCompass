# Multimodal Social Understanding — Full Stack

AI system for real-time social-state analysis from webcam video (Face + Audio + Text), with a PyTorch classifier and React dashboard.

## Project layout

```
ML/
├── backend/          # FastAPI + AI pipeline + training
│   ├── main.py       # API server
│   ├── model.py      # PyTorch MLP (6 → 4 classes)
│   ├── train.py      # Train on processed CSV
│   ├── extract_features.py
│   └── ...
└── frontend/         # React + Tailwind dashboard
    └── src/components/
        ├── WebcamStream.jsx
        └── Dashboard.jsx
```

## Quick start

### 1. Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Bootstrap synthetic data + train (when DAiSEE not available yet)
python generate_synthetic_data.py
python train.py

# Start API
python main.py
```

API: http://localhost:8000  
Docs: http://localhost:8000/docs

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

UI: http://localhost:5173

### 3. Real DAiSEE data (optional)

```powershell
cd backend
python extract_features.py --labels-csv path/to/TrainLabels.csv --video-root path/to/videos --max-videos 10
python train.py
```

## Feature vector (6 dimensions, 0..1)

| Feature | Source |
|---------|--------|
| happy | DeepFace |
| sad | DeepFace |
| eye_contact | MediaPipe Face Mesh |
| audio_stress | HuggingFace Wav2Vec2 |
| neg_sentiment | Whisper + RoBERTa |
| context_trigger | Heuristic fusion |

## Social states (4 classes)

`Bored`, `Engaged`, `Uncomfortable`, `Interested`

## API endpoints

| Endpoint | Description |
|----------|-------------|
| `POST /api/process-frame` | Webcam frame → features + smoothed state |
| `GET /api/analytics` | Dashboard statistics + insight log |
| `GET /api/health` | Health check |

## Sliding window + cooldown

Implemented in `backend/sliding_window.py`:
- **Window:** last 12 predictions, majority vote (≥60%) required to change state
- **Cooldown:** 4 seconds after a state change before another switch is allowed

## Notes

- First run downloads heavy models (DeepFace, Whisper, Transformers).
- FFmpeg required for video audio extraction (`extract_features.py`).
- For production, set `VITE_API_URL` in frontend if API is not proxied.
