"""
Student Support Chatbot - Backend
----------------------------------
A lightweight Flask API that answers student FAQs (admissions, fees, courses)
using simple NLP: TF-IDF vectorization + cosine similarity to match a user's
message against a bank of known intent patterns.

Run:
    pip install -r requirements.txt
    python app.py

The server starts on http://localhost:5000
"""

import json
import random
import re
from pathlib import Path

from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
INTENTS_PATH = BASE_DIR / "intents.json"

# Below this similarity score, we treat the message as "not understood"
CONFIDENCE_THRESHOLD = 0.30

app = Flask(__name__)


# ---------------------------------------------------------------------------
# CORS (manual, so we don't depend on the flask-cors package)
# ---------------------------------------------------------------------------
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/api/chat", methods=["OPTIONS"])
@app.route("/api/health", methods=["OPTIONS"])
def handle_options():
    return "", 204


# ---------------------------------------------------------------------------
# NLP Engine
# ---------------------------------------------------------------------------
class FAQMatcher:
    """Simple intent classifier using TF-IDF + cosine similarity."""

    def __init__(self, intents_path: Path):
        with open(intents_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.intents = data["intents"]

        # Flatten (pattern -> intent index) so we can look up which intent
        # a matched pattern belongs to.
        self.patterns = []
        self.pattern_to_intent = []
        for idx, intent in enumerate(self.intents):
            for pattern in intent["patterns"]:
                self.patterns.append(self._normalize(pattern))
                self.pattern_to_intent.append(idx)

        self.vectorizer = TfidfVectorizer()
        self.pattern_vectors = self.vectorizer.fit_transform(self.patterns)

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def match(self, message: str):
        """Return (intent_dict, confidence, category) for the best match."""
        normalized = self._normalize(message)
        if not normalized:
            return None, 0.0, None

        query_vec = self.vectorizer.transform([normalized])
        similarities = cosine_similarity(query_vec, self.pattern_vectors)[0]

        best_idx = similarities.argmax()
        best_score = float(similarities[best_idx])

        if best_score < CONFIDENCE_THRESHOLD:
            return None, best_score, None

        intent_idx = self.pattern_to_intent[best_idx]
        intent = self.intents[intent_idx]
        return intent, best_score, intent.get("category")

    def respond(self, message: str):
        intent, score, category = self.match(message)
        if intent is None:
            return {
                "reply": (
                    "I'm not quite sure I understood that. I can help with "
                    "admissions, fees, or course-related questions — could you "
                    "rephrase, or ask me something like 'What are the admission "
                    "requirements?'"
                ),
                "tag": "unknown",
                "category": None,
                "confidence": round(score, 3),
            }

        return {
            "reply": random.choice(intent["responses"]),
            "tag": intent["tag"],
            "category": category,
            "confidence": round(score, 3),
        }


matcher = FAQMatcher(INTENTS_PATH)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "intents_loaded": len(matcher.intents)})


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    message = payload.get("message", "")

    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Field 'message' is required."}), 400

    result = matcher.respond(message)
    return jsonify(result)


@app.route("/api/faqs", methods=["GET"])
def list_faqs():
    """Convenience endpoint: returns all known FAQs grouped by category."""
    grouped = {}
    for intent in matcher.intents:
        if intent["category"] == "general":
            continue
        grouped.setdefault(intent["category"], []).append({
            "tag": intent["tag"],
            "sample_question": intent["patterns"][0],
            "answer": intent["responses"][0],
        })
    return jsonify(grouped)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
