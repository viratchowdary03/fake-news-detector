"""
Fake News Detector — backend
=============================
Serves the interface and a /predict API backed by the TF-IDF + Logistic
Regression model trained in the notebook (vectorizer.jb + lr_model.jb).

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000

Optional environment variables:
    PORT=5000       port to listen on
    HOST=127.0.0.1  interface to bind (use 0.0.0.0 only if you really mean to
                    expose the app on your network)
    FLASK_DEBUG=1   enable Flask's debugger/reloader (development only)
"""

import json
import os
import re
import string
from datetime import datetime
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
# Reject oversized request bodies outright (1 MB is far more than any article).
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024

MIN_CHARS = 40
MAX_CHARS = 50_000

# ---------------------------------------------------------------------------
# Load the trained model + vectorizer (created by train_compare_models.py or
# by the notebook's last cell). The path is resolved from this file's location,
# so the app works no matter which folder it is started from.
# ---------------------------------------------------------------------------
MODEL_DIR = BASE_DIR / "model"
vectorizer = None
model = None
MODEL_LOAD_ERROR = None

try:
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.jb")
    model = joblib.load(MODEL_DIR / "lr_model.jb")
except Exception as exc:  # noqa: BLE001
    MODEL_LOAD_ERROR = str(exc)

# ---------------------------------------------------------------------------
# Optional: model evaluation metrics (confusion matrix + multi-model
# comparison), produced by running train_compare_models.py once against
# the Fake.csv / True.csv dataset files. This is whole-model performance info, not
# per-article confidence, so it's safe to show as plain numbers/percentages.
# ---------------------------------------------------------------------------
MODEL_METRICS_PATH = MODEL_DIR / "model_metrics.json"
model_metrics = None
try:
    with open(MODEL_METRICS_PATH, encoding="utf-8") as f:
        model_metrics = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    model_metrics = None


def clean_text(text: str) -> str:
    """Same cleaning function used to train the model — must match exactly."""
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub("[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", "", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return text


def top_contributing_words(cleaned: str, top_n: int = 8):
    """
    Explainability: for a linear TF-IDF model, a word's push toward FAKE (0)
    or REAL (1) is (tfidf weight of that word) * (its logistic-regression
    coefficient). We surface the strongest few in each direction so the
    report can show *why*, without exposing a raw confidence percentage.
    """
    vec = vectorizer.transform([cleaned])
    coefs = model.coef_[0]
    feature_names = vectorizer.get_feature_names_out()

    contributions = []
    for idx in vec.nonzero()[1]:
        weight = vec[0, idx] * coefs[idx]
        contributions.append((feature_names[idx], weight))

    contributions.sort(key=lambda pair: pair[1])
    toward_fake = [w for w, s in contributions if s < 0][:top_n]
    toward_real = [w for w, s in contributions[::-1] if s > 0][:top_n]
    return toward_fake, toward_real


def length_category(word_count: int) -> str:
    if word_count < 150:
        return "Short"
    if word_count <= 500:
        return "Medium"
    return "Long"


def text_stats(raw_text: str) -> dict:
    words = raw_text.split()
    sentences = re.split(r"[.!?]+", raw_text)
    sentences = [s for s in sentences if s.strip()]
    exclamations = raw_text.count("!")
    all_caps_words = [w for w in words if len(w) > 2 and w.isupper()]
    reading_seconds = max(1, round(len(words) / 3.5))  # ~200 wpm

    return {
        "wordCount": len(words),
        "sentenceCount": len(sentences),
        "charCount": len(raw_text),
        "exclamationCount": exclamations,
        "capsWordCount": len(all_caps_words),
        "readingTimeSeconds": reading_seconds,
        "lengthCategory": length_category(len(words)),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.errorhandler(413)
def too_large(_err):
    return jsonify({"error": "Request too large."}), 413


@app.route("/api/predict", methods=["POST"])
def predict():
    if MODEL_LOAD_ERROR:
        # Don't leak internal paths/exception text to the client.
        return jsonify({
            "error": (
                "The model is not available on the server. Run "
                "`python train_compare_models.py` to create the model files "
                "(see README)."
            ),
        }), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object like {\"text\": \"...\"}."}), 400
    text_value = payload.get("text")
    if not isinstance(text_value, str):
        return jsonify({"error": "The \"text\" field must be a string."}), 400
    raw_text = text_value.strip()

    if len(raw_text) < MIN_CHARS:
        return jsonify({
            "error": f"Please paste a longer passage (at least {MIN_CHARS} characters) for a reliable scan."
        }), 400
    if len(raw_text) > MAX_CHARS:
        return jsonify({
            "error": f"That text is too long. Please keep it under {MAX_CHARS:,} characters."
        }), 413

    cleaned = clean_text(raw_text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]  # 0 = fake, 1 = real (per training labels)

    verdict = "REAL" if prediction == 1 else "FAKE"
    toward_fake, toward_real = top_contributing_words(cleaned, top_n=8)
    stats = text_stats(raw_text)

    return jsonify({
        "verdict": verdict,
        "signalWords": {
            "fake": toward_fake,
            "real": toward_real,
        },
        "stats": stats,
        "scannedAt": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
    })


@app.route("/api/health")
def health():
    return jsonify({"modelLoaded": MODEL_LOAD_ERROR is None})


@app.route("/api/model-info")
def model_info():
    """
    Confusion matrix + accuracy/precision/recall/F1 for the deployed model,
    plus an accuracy comparison against other candidate models — all
    computed once on the held-out test set by train_compare_models.py, not
    per article. Returns null fields if that script hasn't been run yet.
    """
    if model_metrics is None:
        return jsonify({
            "available": False,
            "message": (
                "Run train_compare_models.py against Fake.csv/True.csv "
                "to generate model/model_metrics.json."
            ),
        })
    return jsonify({"available": True, **model_metrics})


if __name__ == "__main__":
    # Debug mode exposes an interactive debugger that can run arbitrary code,
    # so it is OFF by default. Opt in for local development with FLASK_DEBUG=1.
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
    )
