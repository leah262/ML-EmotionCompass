# ארכיטקטורת הפרויקט — הסבר מפורט

## תמונה כללית

```
[מצלמה / וידאו DAiSEE]
        │
        ▼
┌───────────────────────────────────────┐
│  מודלי תפיסה (Perception)             │
│  DeepFace · MediaPipe · Whisper · BERT│
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│  feature_builder  →  וקטור (6,)       │
│  [happy, sad, eye_contact, ...]       │
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│  PyTorch MLP  →  4 מחלקות              │
│  Bored · Engaged · Uncomfortable · Interested
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│  Sliding Window + Cooldown            │
│  (מניעת "ריצוד" במצב)                 │
└───────────────────────────────────────┘
        │
        ▼
   [React Dashboard]
```

---

## שורש המאגר (`ML-EmotionCompass/`)

| קובץ / תיקיה | תפקיד |
|--------------|--------|
| `README.md` | הוראות הרצה קצרות |
| `ARCHITECTURE.md` | מסמך זה |
| `.gitignore` | קבצים שלא נכנסים ל-Git (venv, node_modules, משקולות) |

### קבצי אב-טיפוס (Phase 1–2 — לפני Full Stack)

| קובץ | תפקיד |
|------|--------|
| `feature_builder.py` | **חוזה הנתונים.** מקבל פלט גולמי מ-4 מודלים ומחזיר וקטור `(6,)` קבוע |
| `mock_models.py` | מדמה פלט של DeepFace/MediaPipe/BERT לבדיקות בלי GPU |
| `train.py` (שורש) | מאמן MLP על **נתונים סינתטיים** — 7 מחלקות (גרסה מוקדמת) |
| `test_pipeline.py` | בדיקת קצה-לקצה: mock → feature_builder → מודל |
| `build_daisee_dataset.py` | CLI לחילוץ תכונות מ-DAiSEE (קורא ל-`pipeline/`) |
| `download_daisee.py` | הורדת DAiSEE מ-Kaggle |
| `requirements.txt` | תלויות לשלב הפרוטוטיפ |

---

## `pipeline/` — חילוץ תכונות מ-DAiSEE (Batch)

עיבוד **אלפי סרטונים** לקובץ CSV לאימון.

| קובץ | תפקיד |
|------|--------|
| `config.py` | קבועים: שמות תכונות, מודלים, עמודות CSV |
| `labels.py` | נרמול CSV של DAiSEE + מיפוי תווית → מצב חברתי |
| `video_io.py` | מוצא נתיב `.mp4` לפי `clip_id` |
| `model_registry.py` | טוען מודels כבדים פעם אחת (Whisper, BERT, MediaPipe) |
| `utils.py` | עזר: ממוצע ציוני HuggingFace, נרמול stress |
| `processor.py` | מריץ vision+audio+text על סרטון אחד → `feature_builder` |
| `dataset_builder.py` | לולאה על כל ה-CSV, כותב `processed_social_dataset.csv` |
| `extractors/vision.py` | DeepFace + MediaPipe על פריימים |
| `extractors/audio.py` | חילוץ אודיו + Wav2Vec2 emotion |
| `extractors/text.py` | Whisper + RoBERTa sentiment |

**זרימה:** `build_daisee_dataset.py` → `dataset_builder.build_dataset()` → CSV

---

## `backend/` — שרת Production + AI

| קובץ | תפקיד |
|------|--------|
| `main.py` | **FastAPI** — `/api/process-frame`, `/api/analytics`, `/api/health` |
| `config.py` | קבועים: 4 מחלקות, sliding window, נתיבי קבצים |
| `feature_builder.py` | אותו חוזה `(6,)` כמו בשורש |
| `model.py` | **רשת נוירונים** — MLP: `6 → 32 → 16 → 4` |
| `train.py` | טוען CSV, מאמן, שומר `social_model.pth` |
| `generate_synthetic_data.py` | יוצר CSV סינתטי כשאין DAiSEE |
| `extract_features.py` | גרסת batch דומה ל-`pipeline/` (בתוך backend) |
| `perception.py` | DeepFace, MediaPipe, Whisper, BERT — runtime |
| `inference_service.py` | מעבד פריים מהמצלמה + חיזוי + analytics |
| `sliding_window.py` | **חלון הזזה (12)** + **Cooldown (4 שניות)** |
| `analytics.py` | סטטיסטיקות לדשבורד |
| `requirements.txt` | תלויות Python |
| `data/` | CSV מעובד (לא ב-Git) |
| `social_model.pth` | משקולות מאומנות (לא ב-Git) |
| `venv/` | סביבה וירטואלית (לא ב-Git) |

### זרימת `/api/process-frame`

1. Frontend שולח `frame_base64` (+ אודיו אופציונלי)
2. `perception.py` — רגשות פנים, מבט, stress, sentiment
3. `feature_builder.py` — וקטור `(6,)`
4. `model.py` — logits → softmax → מחלקה
5. `sliding_window.py` — מייצב את המצב
6. `analytics.py` — רושם לאירועים
7. JSON חוזר ל-React

---

## `frontend/` — דשבורד React

| קובץ | תפקיד |
|------|--------|
| `package.json` | תלויות: React, Vite, Tailwind, react-webcam |
| `vite.config.js` | dev server + proxy ל-`/api` → localhost:8000 |
| `tailwind.config.js` | צבעי מצבים (Engaged=ירוק, וכו') |
| `index.html` | דף HTML ראשי |
| `src/main.jsx` | נקודת כניסה React |
| `src/App.jsx` | מנהל session, insights, analytics |
| `src/index.css` | Tailwind + עיצוב glass/metrics |
| `src/api/client.js` | קריאות fetch ל-backend |
| `src/components/WebcamStream.jsx` | מצלמה → שליחת פריימים כל ~1.5 שניות |
| `src/components/Dashboard.jsx` | מדדים, מצב חברתי, לוג insights |

### זרימת UI

1. משתמש לוחץ **Start Analysis**
2. `WebcamStream` לוכד פריים → `POST /api/process-frame`
3. `Dashboard` מציג bars, state badge, insights
4. כל 4 שניות — `GET /api/analytics`

---

## וקטור התכונות — `(6,)`

| # | שם | מקור | טווח |
|---|-----|------|------|
| 0 | happy | DeepFace | 0–1 |
| 1 | sad | DeepFace | 0–1 |
| 2 | eye_contact | MediaPipe gaze | 0–1 |
| 3 | audio_stress | Wav2Vec2 | 0–1 |
| 4 | neg_sentiment | RoBERTa LABEL_0 | 0–1 |
| 5 | context_trigger | stress גבוה + eye_contact נמוך | 0 או 1 |

---

## מחלקות פלט (Backend)

| מחלקה | משמעות |
|--------|---------|
| **Engaged** | מעורב, פנים חיוביות, קשר עין |
| **Interested** | engagement גבוה מאוד |
| **Bored** | שעמום, מבט נוטה |
| **Uncomfortable** | stress / sentiment שלילי / אי-נוחות |

---

## Sliding Window + Cooldown

מוגדר ב-`backend/sliding_window.py`:

- **Window:** 12 חיזויים אחרונים
- **שינוי מצב:** רק אם ≥60% מהחלון מסכימים על מחלקה חדשה
- **Cooldown:** 4 שניות אחרי שינוי — לא מאפשר "קפיצות" מהירות
- **Insight:** הודעה טקסטואלית (למשל "Engagement dropping…")

---

## מה ל-Git ומה לא

| נכנס ל-Git | לא נכנס |
|------------|---------|
| כל קוד `.py`, `.jsx` | `venv/`, `node_modules/` |
| `requirements.txt`, `package.json` | `social_model.pth` |
| README, ARCHITECTURE | `backend/data/*.csv` |

---

## הערה על תיקיות כפולות

אם קיימות גם `Desktop/ML/backend` ו-`Desktop/ML/frontend` **מחוץ** ל-`ML-EmotionCompass` — אלו עותקים ישנים.  
**עבוד רק מתוך `ML-EmotionCompass/`** — שם נמצא `.git` וה-remote ל-GitHub.
