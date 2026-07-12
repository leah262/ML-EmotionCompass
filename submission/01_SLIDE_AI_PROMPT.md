# Prompt for AI slide builders (Gamma / Beautiful.ai / ChatGPT+Canva / Claude / Tome)

Copy **everything below the line** into the AI tool.  
Replace the placeholders `[שם...]` before pasting.

---

## PROMPT START

You are an expert academic presentation designer for a Computer Science / Machine Learning student project defense.

Create a **professional Hebrew presentation** of **22 slides** (allowed range 15–25).  
Output format: one slide at a time with:
- Slide number and Hebrew title
- Exact bullet text to put on the slide (short, readable, not paragraphs)
- Speaker notes (what to say in ~40–70 seconds)
- Visual instruction (diagram / table / code block / screenshot placeholder)
- Suggested layout (title + bullets / two columns / flowchart / code + caption)

### Design rules
- Clean academic look: white/light background, dark text, one accent color **teal/blue** (#0d9488 or #2563eb). Avoid purple gradients, cream+terracotta, and neon glow.
- Clear titles, slide numbers bottom-left like `3 / 22`
- Minimal text per slide (max ~6 bullets)
- Include diagrams and code snippets as specified
- Language: **Hebrew** for titles and bullets; keep code, file names, library names, API paths in **English**
- Brand name on slides: **EmotionCompass** (product) / **ML-EmotionCompass** (repo)

### Project identity (fill if blank)
- Project name: **ML-EmotionCompass / EmotionCompass**
- Team: **[שם סטודנט 1], [שם סטודנט 2], [שם סטודנט 3]**
- Course: **[שם הקורס]**
- Institution: **[שם המוסד]**
- Date: **[תאריך]**
- GitHub: **[קישור לרפו]**

---

## FULL PROJECT CONTENT TO USE (DO NOT INVENT OTHER MODELS)

### Problem
In conversations, teaching, and coaching, it is hard to continuously read whether the other person is engaged, bored, interested, or uncomfortable. Classic emotion APIs (happy/sad) do not map directly to actionable social coaching.

### Goals
1. Capture face + voice from a webcam in real time
2. Fuse multimodal signals into a fixed **6-D feature vector**
3. Classify into **4 social states** with a small PyTorch MLP
4. Smooth unstable predictions and show coaching tips in a React dashboard
5. Optionally train from synthetic data or DAiSEE video batch extraction

### Target users
Students, presenters, facilitators, conversation coaches who want live feedback on the listener’s social state.

### Four social states
| State | Color | Meaning |
|-------|-------|---------|
| Engaged | #22c55e | Attentive, present |
| Interested | #3b82f6 | Curiosity / leaning in |
| Bored | #6b7280 | Low engagement |
| Uncomfortable | #f97316 | Tension / discomfort |

### Six features (feature vector)
`happy`, `sad`, `eye_contact`, `audio_stress`, `neg_sentiment`, `context_trigger`  
All continuous in [0,1] except `context_trigger` ∈ {0,1}.

`context_trigger = 1` when `audio_stress ≥ 0.45` AND `eye_contact ≤ 0.45`.

### Architecture (must draw this flowchart on a slide)

```
Browser (React + Vite)
  Webcam JPEG base64 + Mic WAV base64 (every ~2s)
        │
        ▼  POST /api/process-frame
FastAPI backend (Python 3.10)
  InferenceService
    1) decode frame/audio
    2) MediaPipe FaceLandmarker → gaze + blendshapes
       (+ DeepFace optional; skipped in live mode)
    3) mic energy → audio_stress  (Whisper/wav2vec/RoBERTa skipped live)
    4) feature_builder → vector (6,)
    5) SocialUnderstandingModel MLP → 4-class softmax
    6) SessionSmoother + RecommendationTracker
    7) AnalyticsStore
        │
        ▼ JSON
Dashboard: state, confidence, signal bars, tips
```

### MLP architecture (must show on a slide as code + diagram)
File: `backend/model.py` — class `SocialUnderstandingModel`

```
Input (6)
  → Linear(6, 64) + ReLU + Dropout(0.2)
  → Linear(64, 32) + ReLU + Dropout(0.2)
  → Linear(32, 4)
  → Softmax / temperature T=2.8
```

Weights file: `backend/social_model.pth`

### Live vs batch AI stack (must show as comparison table)

| Model | Role | Live demo | Batch / training data |
|-------|------|-----------|------------------------|
| MediaPipe FaceLandmarker | Landmarks + blendshapes (gaze, smile, tension) | YES | YES |
| DeepFace (emotion) | happy/sad etc. | SKIPPED (`LIVE_SKIP_DEEPFACE=True`) | YES |
| Mic RMS energy | Pseudo audio stress | YES | optional |
| Whisper `base` | Speech→text | SKIPPED (`LIVE_FAST_MODE=True`) | YES |
| wav2vec emotion HF model | Vocal stress | SKIPPED live | YES |
| RoBERTa sentiment | Negative tone from text | SKIPPED live | YES |
| Custom MLP `social_model.pth` | 6→4 social states | ALWAYS | trained offline |

HuggingFace IDs:
- Audio: `harshit345/xlsr-wav2vec2-speech-emotion-recognition`
- Sentiment: `cardiffnlp/twitter-roberta-base-sentiment`

### Key technologies
Frontend: React 18, Vite 6, Tailwind, react-webcam  
Backend: FastAPI, Uvicorn, PyTorch, OpenCV, MediaPipe, DeepFace, Whisper, Transformers, Librosa, NumPy, Pandas  
Data: synthetic generator + optional DAiSEE pipeline  
Tooling: Git, Python 3.10 venv, npm, Cursor / ChatGPT as coding assistants

### Alternatives considered (for methodology slides)
1. End-to-end deep video model (slow, heavy GPU, hard to debug)
2. Rule-based thresholds only (no learning, brittle)
3. Cloud emotion APIs only (privacy, cost, latency, no custom social states)
4. **Chosen:** modular perception → fixed features → small MLP + React live UI (explainable, runs on CPU, teachable)

### Development phases
1. Feature contract + mock models (`feature_builder.py`, `mock_models.py`)
2. MLP prototype training
3. FastAPI + React fullstack live loop
4. Real perception (MediaPipe Tasks API, DeepFace, HF models)
5. Live performance hardening (fast mode, skip DeepFace, preload landmarker, frame lock)
6. Synthetic training data + smoothing + recommendations

### Code we wrote vs pretrained
**Written by the team:** feature fusion, MLP definition, training loop, synthetic data generator, FastAPI orchestration, smoothing, recommendations, React dashboard, audio capture PCM→WAV, Vite proxy, live fast-path design.

**Pretrained / third-party:** MediaPipe FaceLandmarker weights, DeepFace emotion models, Whisper, wav2vec HF checkpoint, RoBERTa sentiment, React/Vite/FastAPI frameworks.

### Challenges & solutions (must appear)
1. MediaPipe removed `mp.solutions` → migrated to Tasks FaceLandmarker + `face_landmarker.task` + compat wrapper `FaceMeshCompatResult`
2. DeepFace / Whisper / wav2vec too slow on CPU for live → `LIVE_FAST_MODE` + `LIVE_SKIP_DEEPFACE`; MediaPipe blendshapes + mic energy substitute
3. HuggingFace SSL certificate failures hanging requests → fail-fast flags; never load HF on live path
4. Multiple Uvicorn processes on port 8000 freezing UI → single backend, `reload=False`, frame lock
5. Flickering class labels → sliding window / EMA smoother + cooldown + confidence threshold
6. Docs vs code drift (7-class early prototype vs 4-class production) → standardize on 4 states in backend

### Demo script (for live demo slide)
1. Start backend: `backend/venv/Scripts/python.exe main.py` → http://localhost:8000
2. Start frontend: `npm run dev` → http://localhost:5173
3. Allow camera + mic → Start session
4. Show Engaged (look at camera, speak calmly)
5. Show Bored (look away, flat energy)
6. Show Uncomfortable (tense face / raised voice)
7. Point to signal bars + coaching tip (“Try this”)

### Success metrics
- Live frame latency target: under ~1–2s (achieved ~tens–hundreds of ms after fast mode)
- Stable state (not flickering every frame)
- Face detection feedback when no face
- Useful tip when a state stays high-confidence (~5 frames @ ≥0.65, tip cooldown 30s)
- Training: stratified split, class weights, early stopping → `social_model.pth`

### Limitations
- Live path does not run Whisper/DeepFace/wav2vec (reduced audio/text fidelity)
- Synthetic training ≠ real human distribution
- Eye-contact heuristic is approximate (2D landmarks)
- Single face only (`num_faces=1`)
- CPU-only default
- No production auth / multi-user scaling

### Future work
- Re-enable HF models asynchronously / on GPU
- Train on labeled real conversations
- Calibration per user
- Mobile app
- Privacy mode (on-device only)
- A/B study with facilitators

---

## SLIDE-BY-SLIDE REQUIREMENTS (build exactly these 22)

### Slide 1 — שער
Title: EmotionCompass  
Subtitle: מערכת מולטימודלית להבנת מצב חברתי בזמן אמת  
Team names, course, date  
Visual: abstract camera + waveform motif (not purple)

### Slide 2 — סדר יום
Numbered agenda matching sections: פתיחה → מתודולוגיה → כלי AI → פיתוח → הדגמה → תוצאות → סיכום

### Slide 3 — הבעיה
Bullets: קושי לקרוא engagement בזמן אמת; רגשות קלאסיים ≠ מצבים חברתיים; צורך במשוב actionable למנחה/מרצה/סטודנט

### Slide 4 — מטרות ויעדים
4–5 measurable goals from “Goals” above

### Slide 5 — קהל יעד ושימוש
Personas + intended use scenarios (lecture check-in, conversation practice, demo coaching)

### Slide 6 — חלופות שנבחנו
Table of 4 alternatives + why rejected

### Slide 7 — למה בחרנו בפתרון הזה
Explainability, CPU realtime, modular teaching pipeline, custom 4 states

### Slide 8 — ארכיטקטורה (דיאגרמה)
Full flowchart from Architecture section; label folders `frontend/`, `backend/`, `pipeline/`

### Slide 9 — טכנולוגיות וכלים
Two columns: Frontend stack / Backend+ML stack

### Slide 10 — זרימת נתונים: מפיצ’רים למצב
Show the 6 features → MLP → 4 states with colors

### Slide 11 — מודל הסיווג (MLP) + קוד
Show architecture diagram AND this code snippet:

```python
# backend/model.py
class SocialUnderstandingModel(nn.Module):
    def __init__(self, input_dim=6, hidden1=64, hidden2=32, num_classes=4, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )
```

### Slide 12 — כלי AI בפרויקט (מפת סקירה)
Icons/cards for: MediaPipe, DeepFace, Whisper, wav2vec, RoBERTa, Custom MLP, Cursor/ChatGPT (dev AI)

### Slide 13 — AI בזמן אמת מול Batch (טבלה)
Use the Live vs batch table exactly

### Slide 14 — שימוש ב-AI לפיתוח (Cursor / ChatGPT)
Purposes: scaffolding FastAPI/React, MediaPipe migration, debugging freezes, synthetic data, docs  
Include 2 example prompt strategies (short):
1. “Migrate FaceMesh from mp.solutions to Tasks FaceLandmarker; keep multi_face_landmarks compat for feature_builder”
2. “Live path must never load Whisper/HF; use mic RMS + MediaPipe blendshapes only; keep batch path intact”

Pros/cons of coding AI: speed vs hallucination / version drift

### Slide 15 — תהליך הפיתוח
Timeline of 6 phases; mark what was custom code vs pretrained

### Slide 16 — אתגרים ופתרונות
4 challenge→solution pairs from Challenges section (icons + short text)

### Slide 17 — עבודה שיתופית
Git branching, task split placeholders:
- Backend / ML: **[שם]**
- Frontend / UX: **[שם]**
- Data / docs / demo: **[שם]**  
Tools: GitHub, shared prompts, pair debugging

### Slide 18 — הדגמה חיה (תסריט)
Numbered demo steps + screenshot placeholders:
`[SCREENSHOT: Dashboard idle]`  
`[SCREENSHOT: Live Engaged]`  
`[SCREENSHOT: Tip Uncomfortable]`

### Slide 19 — ממשק משתמש
Wireframe-like callouts: camera, mood card, signal bars, tips, session chips

### Slide 20 — תוצאות, מדדים ומגבלות
Left: success metrics  
Right: limitations

### Slide 21 — מבט לעתיד + לקחים
Future work + 3 lessons for future students

### Slide 22 — תודה / שאלות
Team contacts placeholders + GitHub link + “Questions?”

---

## EXTRA VISUALS TO GENERATE
1. System architecture flowchart (Slide 8)
2. Feature→MLP→State pipeline (Slide 10)
3. Live vs Batch comparison table (Slide 13)
4. Challenge→Solution cards (Slide 16)
5. UI annotated mock (Slide 19)

## SPEAKER TIME BUDGET (~20 min talk)
Slides 1–5: 4 min  
6–11: 5 min  
12–14: 4 min  
15–17: 3 min  
18–19 live demo: 4–5 min  
20–22: 2–3 min  
Leave 5–10 min for Q&A

## OUTPUT RULES
- Do not invent team members, accuracy percentages, or papers we did not use
- If a metric is unknown, write “נמדד דמו: latency נמוך אחרי fast mode” instead of fake %
- Keep Hebrew natural and academic, not marketing fluff
- After all slides, also output a one-page “notes for PDF export” checklist

## PROMPT END
