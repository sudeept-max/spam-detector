# Spam Message Detector

A web app that detects spam messages using **supervised learning** and **text preprocessing**. Built with Flask, scikit-learn, and NLTK.

## Features

- **Text preprocessing**: lowercasing, URL/email removal, punctuation stripping, tokenization, stop-word removal, Porter stemming
- **Model**: TF-IDF vectorization + Multinomial Naive Bayes (trained on UCI SMS Spam Collection)
- **Web UI**: Single-page interface to paste a message and get a spam/ham classification with confidence

## Setup

1. Create a virtual environment (recommended):

   ```bash
   python3 -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Train the model (uses built-in `data/sms_spam.csv`; no download required):

   ```bash
   python train_model.py
   ```

   On first run, the app will also train automatically if `model.joblib` is missing. To use the full UCI SMS dataset instead, delete `data/sms_spam.csv` and run `train_model.py` again (it will download the dataset).

## Run

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), paste a message, and click **Classify**.

## Run on mobile & share via WhatsApp

**Same WiFi (phone + computer):**

1. Start the app: `python app.py`
2. In the terminal you’ll see a line like: `Open on your phone (same WiFi):  http://192.168.1.x:5000`
3. **Send that link to yourself on WhatsApp** (e.g. in a chat or “Message yourself”).
4. On your phone, open the chat, tap the link, and the Spam Detector will open in the browser. You can paste a message and tap **Classify**.

**Requirements:** Phone and computer must be on the **same Wi‑Fi**. Keep the terminal (and app) running on the computer while you use it on the phone.

**Use from anywhere (optional):** To get a link that works from any network (and that you can share with others on WhatsApp), deploy the app to a free host (e.g. [Render](https://render.com), [Railway](https://railway.app), or [PythonAnywhere](https://www.pythonanywhere.com)) and share the public URL.

## API

- **POST /predict**  
  Body: `{ "message": "Your text here" }`  
  Returns: `{ "label": "spam"|"ham", "confidence": 0.95, "processed": "..." }`

## Project layout

- `app.py` — Flask app and `/predict` endpoint
- `text_preprocessing.py` — NLTK-based preprocessing pipeline
- `train_model.py` — Dataset download, preprocessing, TF-IDF + Naive Bayes training
- `templates/index.html` — Frontend page
- `static/style.css`, `static/script.js` — Styling and classify/clear logic
- `data/sms_spam.csv` — Created automatically from downloaded UCI SMS dataset (TSV)
- `model.joblib` — Saved pipeline (created when you run `train_model.py` or on first app run)
# spam-detector
