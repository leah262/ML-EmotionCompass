# Submission Checklist

## One-time setup

```powershell
.\setup.bat
```

## Run the application

Open two terminals from the repository root:

```powershell
backend\run.bat
```

```powershell
frontend\run.bat
```

Open <http://localhost:5173>, press **Start session**, and allow camera and
microphone access.

## Verify before submission

```powershell
backend\check.bat
cd frontend
npm run build
```

Expected results:

- 12 backend tests pass
- the production frontend bundle builds successfully
- `/api/health` returns `{"status":"ready"}`
- the camera preview starts after browser permission is granted
- the dashboard receives a new reading approximately every two seconds

## Required local artifacts

These files are intentionally excluded from Git and must be supplied through a
trusted release package:

- `backend/affect_model.pth`
- `backend/affect_model.pth.sha256`
- `backend/models/face_landmarker.task`

The raw `DB/` dataset and extracted CSV are development inputs, not submission
runtime requirements.

## Presentation accuracy note

The original presentation captures the product concept and visual identity.
The submitted implementation intentionally differs in several technical
details:

- 13 robust features replace the degenerate six-feature prototype
- `AffectClassifier` replaces the old `SocialUnderstandingModel` name
- MediaPipe plus deterministic PCM prosody replace heavy live models
- actor-disjoint `StratifiedGroupKFold` and held-out actors prevent leakage
- authentication, payload limits, session TTL, and artifact hashes are enabled

Use `docs/ARCHITECTURE.md` and the current `/api/meta` response as the source of
truth during the technical demonstration.
