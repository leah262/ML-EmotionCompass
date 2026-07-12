# מקורות (Sources / References)

## מאמרים ומודלים
1. **MediaPipe Face Landmarker** — Google MediaPipe Tasks  
   https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker  
   Model file: `face_landmarker.task` (Google storage / MediaPipe models)

2. **DeepFace** — Serengil et al.  
   https://github.com/serengil/deepface  

3. **Whisper** — Radford et al., OpenAI  
   https://github.com/openai/whisper  

4. **Wav2Vec2 / Speech Emotion model (HF)**  
   `harshit345/xlsr-wav2vec2-speech-emotion-recognition`  
   https://huggingface.co/harshit345/xlsr-wav2vec2-speech-emotion-recognition  

5. **Twitter RoBERTa Sentiment (cardiffnlp)**  
   `cardiffnlp/twitter-roberta-base-sentiment`  
   https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment  

6. **DAiSEE dataset** (optional training videos)  
   https://iith.ac.in/~daisee-dataset/  
   (או מקורות Kaggle / kagglehub לפי `download_daisee.py`)

## ספריות ופלטפורמות
7. PyTorch — https://pytorch.org/  
8. FastAPI — https://fastapi.tiangolo.com/  
9. React — https://react.dev/  
10. Vite — https://vitejs.dev/  
11. OpenCV — https://opencv.org/  
12. Hugging Face Transformers — https://huggingface.co/docs/transformers  
13. Librosa — https://librosa.org/  

## כלי פיתוח בסיוע AI
14. Cursor — https://cursor.com/  
15. OpenAI ChatGPT / Anthropic Claude (לפי מה שבאמת השתמשתם)  
16. Gamma / Beautiful.ai / Canva (ליצירת המצגת)

## תיעוד פנימי בפרויקט
17. `README.md`  
18. `README.fullstack.md`  
19. `ARCHITECTURE.md` (אם קיים; לבדוק סנכרון מול הקוד לפני ציטוט מספרים)

## איך לצטט במצגת (דוגמה קצרה)
> EmotionCompass משלב MediaPipe FaceLandmarker לניתוח מבט והבעות, ומסווג מצב חברתי באמצעות MLP מותאם אישית שאומן על וקטור פיצ׳רים מולטימודלי [1][6].
