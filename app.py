"""
Flask web app for spam message detection using supervised learning.
Uses text preprocessing and a pre-trained Multinomial Naive Bayes classifier.
"""
import os
import joblib
from flask import Flask, render_template, request, jsonify

from text_preprocessing import preprocess_text

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")

# Load model on startup (train if missing)
_pipeline = None


def get_model():
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    if os.path.exists(MODEL_PATH):
        _pipeline = joblib.load(MODEL_PATH)
        return _pipeline
    from train_model import train
    _pipeline = train()
    return _pipeline


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("message", data.get("text", ""))
    if not text or not str(text).strip():
        return jsonify({"error": "No message provided", "label": None}), 400

    pipeline = get_model()
    processed = preprocess_text(str(text))
    if not processed.strip():
        return jsonify({
            "label": "ham",
            "confidence": 0.5,
            "processed": "",
            "message": "Message had no content after preprocessing.",
        })

    proba = pipeline.predict_proba([processed])[0]
    pred = pipeline.predict([processed])[0]
    label = "spam" if pred == 1 else "ham"
    confidence = float(proba[pred])

    return jsonify({
        "label": label,
        "confidence": round(confidence, 4),
        "processed": processed,
    })


def get_local_ip():
    """Get this machine's local IP so phone can connect on same WiFi."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    get_model()
    port = 5000
    host = "0.0.0.0"  # Allow connections from phone on same WiFi
    local_ip = get_local_ip()
    print("\n  Open on this computer:  http://127.0.0.1:{}\n".format(port))
    if local_ip != "127.0.0.1":
        print("  Open on your phone (same WiFi):  http://{}:{}\n".format(local_ip, port))
        print("  Send that link to yourself on WhatsApp, then open it on mobile.\n")
    app.run(host=host, debug=True, port=port)
