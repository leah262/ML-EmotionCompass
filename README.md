# ML-EmotionCompass — Multimodal Social Understanding

מערכת AI מולטימודלית לניתוח מצב חברתי בזמן אמת (Face + Audio + Text) + רשת נוירונים + דשבורד React.

**מאגר Git:** `ML-EmotionCompass/` (זה שורש הפרויקט ב-GitHub)

## מבנה תיקיות

```
ML-EmotionCompass/
├── backend/          ← שרת FastAPI + מודלים + אימון
├── frontend/         ← דשבורד React + מצלמה
├── pipeline/         ← חילוץ תכונות מ-DAiSEE (batch)
├── feature_builder.py
├── train.py          ← אב-טיפוס Phase 2 (נתונים סינתטיים)
├── test_pipeline.py
└── ARCHITECTURE.md   ← הסבר מפורט על כל קובץ
```

## הרצה מהירה

```powershell
cd ML-EmotionCompass\backend
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org
python generate_synthetic_data.py
python train.py
python main.py
```

```powershell
cd ML-EmotionCompass\frontend
npm install
npm run dev
```

ראה `ARCHITECTURE.md` להסבר מלא על כל שכבה.
