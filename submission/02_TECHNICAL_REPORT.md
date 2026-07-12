# דוח טכני — ML-EmotionCompass (EmotionCompass)

**גרסה:** 1.0  
**תאריך:** [תאריך]  
**צוות:** [שם 1], [שם 2], [שם 3]  
**קורס:** [שם הקורס]  
**מאגר:** [קישור GitHub]

---

## 1. תיאור מפורט של הפרויקט

### 1.1 רקע ובעיה
במצבי שיחה, הוראה והנחיה קשה לעקוב ברציפות אחרי מצב חברתי של בן השיח: האם הוא מעורב (Engaged), משועמם (Bored), מתעניין (Interested) או לא בנוח (Uncomfortable). מודלי רגש קלאסיים (happy/sad) אינם מספקים ישירות משוב coaching שניתן לפעול לפיו.

### 1.2 מטרת המערכת
EmotionCompass היא מערכת מולטימודלית בזמן אמת ש:
1. קולטת פנים וקול מהדפדפן (Webcam + Microphone)
2. מחלצת אותות תפיסה (perception)
3. מאחדת אותם לווקטור קבוע של **6 פיצ׳רים**
4. מסווגת ל־**4 מצבים חברתיים** באמצעות MLP ב־PyTorch
5. מייצבת תחזיות ומציגה טיפים בדשבורד React

### 1.3 קהל יעד
סטודנטים, מרצים, מנחים, ומתרגלים לשיחה/פרזנטציה שרוצים משוב חי על מצב המאזין.

### 1.4 ארכיטקטורה כללית

```
frontend/ (React + Vite + Tailwind)
    │  POST /api/process-frame  (JPEG + WAV base64)
    ▼
backend/main.py (FastAPI)
    └── InferenceService
          ├── perception.py      (MediaPipe / optional DeepFace+HF)
          ├── feature_builder.py (fusion → 6-D)
          ├── model.py           (MLP 6→64→32→4)
          ├── sliding_window.py  (smoothing)
          ├── recommendations.py (coaching tips)
          └── analytics.py
pipeline/                        (batch על וידאו DAiSEE — אופציונלי)
```

### 1.5 חוזה הפיצ׳רים (6)

| פיצ׳ר | תיאור |
|--------|--------|
| `happy` | חיוך / שמחה (DeepFace או blendshapes) |
| `sad` | עצב / הבעת שליליות |
| `eye_contact` | קרבה של מבט למרכז הפריים |
| `audio_stress` | מתח קולי / אנרגיית מיקרופון / מתח פנים |
| `neg_sentiment` | טון שלילי מטקסט או מפנים |
| `context_trigger` | דגל: stress גבוה + eye contact נמוך |

### 1.6 מצבים חברתיים (4)
`Bored`, `Engaged`, `Uncomfortable`, `Interested`  
צבעים: אפור / ירוק / כתום / כחול.

### 1.7 מודל הסיווג
`SocialUnderstandingModel` ב־`backend/model.py`:
- קלט: 6
- שכבות: Linear 6→64 → ReLU → Dropout(0.2) → 64→32 → ReLU → Dropout → 32→4
- Softmax עם טמפרטורה `SOFTMAX_TEMPERATURE=2.8` להפחתת ביטחון יתר
- משקלים: `backend/social_model.pth`

### 1.8 מסלול Live מול Batch
בזמן אמת (`LIVE_FAST_MODE=True`, `LIVE_SKIP_DEEPFACE=True`) המערכת **לא** טוענת Whisper / wav2vec / RoBERTa / DeepFace — כדי למנוע תקיעות על CPU ובעיות SSL מול HuggingFace.  
במקום זאת: MediaPipe FaceLandmarker + אנרגיית מיקרופון (RMS) + blendshapes כתחליף להבעות.

במסלול batch (`pipeline/`) ניתן להריץ את מלוא מחסנית ה־AI לצורך בניית דאטה־סט.

### 1.9 אימון
1. נתונים סינתטיים: `backend/generate_synthetic_data.py` (פרופילים גאוסיים לכל מחלקה)
2. אימון: `backend/train.py` — stratified split, CrossEntropy עם class weights, Adam, early stopping
3. קיצור דרך מהשורש: `python this.py`
4. אופציונלי: חילוץ מ־DAiSEE ואז אימון מחדש

### 1.10 ממשק משתמש
דשבורד EmotionCompass: תצוגת מצלמה, כרטיס מצב נוכחי, פסי אותות (signals), טיפים (“Try this”), היסטוריית session.

### 1.11 הרצה
- Backend: `backend/venv/Scripts/python.exe main.py` → `http://localhost:8000`
- Frontend: `frontend` → `npm run dev` → `http://localhost:5173`
- Proxy של Vite מעביר `/api` ל־8000

---

## 2. שימוש בכלי AI בפרויקט

ראו פירוט מלא בקובץ `03_AI_TOOLS_AND_PROMPTS.md`. סיכום:

| כלי | תפקיד בפרויקט |
|-----|----------------|
| MediaPipe FaceLandmarker | מבט + blendshapes בזמן אמת |
| DeepFace | רגשות פנים (בעיקר batch) |
| OpenAI Whisper | דיבור→טקסט (batch) |
| wav2vec (HF) | סיווג רגש קולי (batch) |
| RoBERTa sentiment (HF) | סנטימנט מטקסט (batch) |
| MLP עצמי (PyTorch) | סיווג מצב חברתי |
| Cursor / ChatGPT | סיוע בפיתוח קוד, דיבוג, תיעוד |

---

## 3. רשימת Prompts מרכזיים

ראו `03_AI_TOOLS_AND_PROMPTS.md` סעיף Prompts.

---

## 4. אתגרים ופתרונות עיקריים
1. שבירת API של MediaPipe (`mp.solutions`) → מעבר ל־Tasks API  
2. מודלים כבדים מקפיאים UI → Fast live path  
3. כשלי SSL מול HuggingFace → הימנעות מטעינה ב־live + fail-fast  
4. מספר שרתי backend על פורט 8000 → תהליך יחיד  
5. ריצוד תוויות → smoothing + cooldown  

---

## 5. מגבלות
- דיוק אודיו/טקסט ב־live מופחת (בלי Whisper/HF)
- אימון סינתטי אינו זהה להתנהגות אנושית אמיתית
- הערכת eye contact היא היוריסטית ב־2D
- פנים בודדות בלבד
- אין אימות משתמשים / סקיילינג לפרודקשן

---

## 6. כיוונים עתידיים
GPU / async ל־HF, אימון על שיחות אמיתיות, כיול אישי, אפליקציית מובייל, מצב פרטיות on-device, מחקר A/B עם מנחים.

---

## 7. מקורות
ראו `04_SOURCES.md`.

---

## 8. נספחים להגשה
- מצגת PDF/PPTX (מ־Gamma / PowerPoint אחרי הפרומפט ב־`01_SLIDE_AI_PROMPT.md`)
- קוד מקור במאגר Git כולל README
- צילומי מסך מהדמו (להוסיף לתיקייה `submission/screenshots/`)
