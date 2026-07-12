# כלי AI בפרויקט + Prompts מרכזיים

מסמך זה מתאים לסעיף 3 בהנחיות ההצגה ולחלק "שימוש בכלי AI" בדוח הטכני.

---

## א. כלי AI בתוך המוצר (Inference)

### 1) MediaPipe FaceLandmarker (Google)
- **תיאור:** מודל landmarks + blendshapes לפנים.
- **מטרה אצלנו:** `eye_contact`, חיוך/עצב/מתח פנים בזמן אמת.
- **שימוש קונקרטי:** `backend/perception.py` → `analyze_gaze()`; קובץ משקולות `backend/models/face_landmarker.task`.
- **יתרונות:** מהיר יחסית על CPU, עובד בלי ענן, מספק blendshapes שימושיים.
- **חסרונות:** API השתנה (Solutions הוסר); דורש הורדת `.task`; רגיש לתאורה/זווית.
- **Live:** כן | **Batch:** כן

### 2) DeepFace
- **תיאור:** ספריית ניתוח רגשות מפנים (emotion).
- **מטרה:** ציוני happy/sad וכו׳ לווקטור הפיצ׳רים.
- **שימוש:** `analyze_face()`; ב־live כבוי כברירת מחדל (`LIVE_SKIP_DEEPFACE=True`).
- **יתרונות:** קל לשימוש, תוצאות רגש מוכרות.
- **חסרונות:** איטי על CPU, הורדות מודלים בטעינה ראשונה, עלול להקפיא דמו חי.
- **Live:** מדלגים | **Batch:** כן

### 3) OpenAI Whisper (`base`)
- **תיאור:** Speech-to-Text.
- **מטרה:** תמלול למיקרו־סנטימנט.
- **שימוש:** `ModelRegistry.whisper()` + `analyze_sentiment()`.
- **יתרונות:** תמלול איכותי יחסית.
- **חסרונות:** כבד ל־live על CPU; לא נטען במסלול המהיר.
- **Live:** מדלגים | **Batch:** כן

### 4) wav2vec Speech Emotion (HuggingFace)
- **מודל:** `harshit345/xlsr-wav2vec2-speech-emotion-recognition`
- **מטרה:** הערכת stress קולי.
- **שימוש:** `audio_pipe()` ב־`perception.py`.
- **יתרונות:** סיווג רגש מאודיו.
- **חסרונות:** תלות ב־HF/SSL; latency גבוה; ב־live מוחלף ב־RMS energy.
- **Live:** מדלגים (תחליף: `analyze_audio_energy`) | **Batch:** כן

### 5) RoBERTa Sentiment (HuggingFace)
- **מודל:** `cardiffnlp/twitter-roberta-base-sentiment`
- **מטרה:** `neg_sentiment` מטקסט.
- **שימוש:** אחרי Whisper ב־batch.
- **יתרונות:** סנטימנט יציב יחסית לטקסט קצר.
- **חסרונות:** דורש תמלול קודם; לא ב־live.
- **Live:** מדלגים (תחליף מפנים) | **Batch:** כן

### 6) SocialUnderstandingModel (MLP עצמי)
- **תיאור:** רשת קטנה שאומנה אצלנו על וקטור 6־ממדי.
- **מטרה:** מיפוי פיצ׳רים → 4 מצבים חברתיים.
- **שימוש:** `backend/model.py` + `social_model.pth`.
- **יתרונות:** קל, מסביר, מהיר, מותאם לבעיה שלנו.
- **חסרונות:** תלוי באיכות הפיצ׳רים ובנתוני האימון (סינתטיים/DAiSEE).

---

## ב. כלי AI לפיתוח (לא במוצר)

### Cursor / ChatGPT / Claude (עוזרי קוד)
- **מטרות:** פיגום FastAPI/React, מיגרציית MediaPipe, אופטימיזציית live path, דיבוג תקיעות, כתיבת תיעוד/מצגת.
- **יתרונות:** האצת פיתוח, הצעות ארכיטקטורה, תיקון שגיאות מהיר.
- **חסרונות:** הזיות API/גרסאות; צריך לבדוק בקוד; עלול לייצר מסמכים לא מסונכרנים לקוד.

### השוואה קצרה (פיתוח)

| צורך | כלי מומלץ | למה |
|------|-----------|-----|
| שינוי קוד עם הקשר לרפו | Cursor | רואה קבצים בפועל |
| טיוטת מצגת/דוח | ChatGPT / Claude / Gamma | טקסט ומבנה |
| עיצוב שקופיות | Gamma / Beautiful.ai / Canva | ויזואליזציה |

---

## ג. Prompts מרכזיים שפיתחנו (אסטרטגיות)

### אסטרטגיה כללית
1. להגדיר **חוזה קבוע** (6 features / 4 states) לפני מימוש מודלים.
2. לבקש שינויים **מודולריים** (perception לחוד, MLP לחוד, UI לחוד).
3. תמיד לציין: **live חייב להישאר מהיר על CPU**.
4. לבקש **לא להמציא APIs** ולבדוק מול הקבצים הקיימים.

---

### Prompt 1 — חוזה פיצ׳רים
```
Build a multimodal social-state pipeline with a FIXED feature vector of 6:
happy, sad, eye_contact, audio_stress, neg_sentiment, context_trigger.
Classify into exactly 4 states: Bored, Engaged, Uncomfortable, Interested.
Do not change the feature contract. Implement feature_builder(deepface, mediapipe, audio, roberta) → np.ndarray shape (6,).
```

### Prompt 2 — MLP + אימון
```
Implement a PyTorch MLP SocialUnderstandingModel: 6 → 64 → 32 → 4 with ReLU and Dropout 0.2.
Train with stratified split, CrossEntropy + class weights, Adam, early stopping.
Save best weights to social_model.pth. Generate synthetic CSV if real data is missing.
```

### Prompt 3 — FastAPI live endpoint
```
Create FastAPI POST /api/process-frame that accepts session_id, frame_base64, optional audio_base64.
Return features, probabilities, smoothed_state, confidence, recommendation, errors, face_detected.
Keep CORS open for local Vite on port 5173.
```

### Prompt 4 — React dashboard
```
Build a React + Vite dashboard named EmotionCompass:
webcam preview, Start/Stop session, current social state card, signal bars for the 6 features,
recommendation banner, session analytics chips. Poll /api/analytics every 4s while running.
Capture a frame every ~2s; never stack overlapping requests.
```

### Prompt 5 — מיגרציית MediaPipe (קריטי)
```
MediaPipe removed mp.solutions.FaceMesh.
Migrate gaze tracking to mediapipe.tasks FaceLandmarker (IMAGE mode), download face_landmarker.task if missing,
and keep a compat object with multi_face_landmarks so feature_builder does not change.
Enable output_face_blendshapes=True.
```

### Prompt 6 — Live fast path (קריטי לביצועים)
```
Live inference freezes on CPU when loading DeepFace / Whisper / HuggingFace wav2vec.
Add LIVE_FAST_MODE and LIVE_SKIP_DEEPFACE.
On live path: MediaPipe only for face; mic RMS energy for audio_stress; neutral sentiment stub;
use blendshapes for happy/sad/face tension. Keep full models available for batch extraction only.
Never retry failed HF downloads in a loop.
```

### Prompt 7 — ייצוב UX
```
Predictions flicker every frame. Add session smoothing with short window, confidence threshold,
cooldown between state flips, and recommendation tips only after the same state repeats with high confidence.
```

### Prompt 8 — דיבוג תקיעות
```
The UI hangs on Start session. Check: multiple uvicorn processes on port 8000, HF SSL retries,
DeepFace first-load downloads, and overlapping process-frame requests. Fix with single backend,
reload=False, frame lock, and frontend inFlight guard.
```

### Prompt 9 — מצגת (השתמשו ב־01_SLIDE_AI_PROMPT.md)
הפרומפט המלא לבניית 22 שקופיות נמצא בקובץ הייעודי.

---

## ד. מה כתבנו בעצמנו מול מה מוכן

| רכיב | מקור |
|------|------|
| `feature_builder`, smoothing, recommendations, InferenceService | קוד צוות |
| `SocialUnderstandingModel` + `train.py` + synthetic generator | קוד צוות |
| FastAPI routes + React UI + audioCapture | קוד צוות |
| MediaPipe / DeepFace / Whisper / HF checkpoints | מודלים מוכנים |
| React, Vite, FastAPI, PyTorch | ספריות מוכנות |

---

## ה. דוגמאות יתרונות/חסרונות לשימוש בכלי AI לפיתוח

**יתרונות שזיהינו**
- מיגרציה מהירה אחרי שבירת API של MediaPipe
- פיגום fullstack בזמן קצר
- ניסוח תיעוד ומבנה מצגת

**חסרונות שזיהינו**
- הצעות ל־`mp.solutions` ישן אחרי שינוי החבילה
- מסמכי ארכיטקטורה שלא תואמים לקוד (חלון smoothing ישן / 7 מחלקות)
- ניסיונות לטעון מודלי HF ב־live למרות בעיית ביצועים/SSL
