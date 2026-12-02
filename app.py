import os
import base64
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # Prototype only; restrict origins before public production use.

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()

@app.get("/")
def home():
    return jsonify({"name": "AI Blind Assist backend", "status": "ok", "health": "/health", "vision": "/vision", "ask": "/ask"})

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": GEMINI_MODEL, "api_key_configured": bool(GEMINI_API_KEY)})

def gemini(parts):
    if not GEMINI_API_KEY:
        return None, (jsonify({"error": "Server is missing GEMINI_API_KEY. Add it in the hosting service's environment variables."}), 500)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    try:
        response = requests.post(
            url,
            params={"key": GEMINI_API_KEY},
            json={"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.3, "maxOutputTokens": 500}},
            timeout=45
        )
    except requests.RequestException as e:
        return None, (jsonify({"error": f"Could not reach Gemini API: {str(e)}"}), 502)
    try:
        data = response.json()
    except ValueError:
        return None, (jsonify({"error": "Gemini returned a non-JSON response."}), 502)
    if not response.ok:
        message = data.get("error", {}).get("message", f"Gemini HTTP {response.status_code}")
        return None, (jsonify({"error": message}), response.status_code if 400 <= response.status_code < 600 else 502)
    try:
        answer = "".join(part.get("text", "") for part in data["candidates"][0]["content"]["parts"]).strip()
    except (KeyError, IndexError, TypeError):
        answer = ""
    if not answer:
        return None, (jsonify({"error": "Gemini returned no text. Try again."}), 502)
    return answer, None

@app.post("/vision")
def vision():
    body = request.get_json(silent=True) or {}
    image_b64 = body.get("image", "")
    mime_type = body.get("mimeType", "image/jpeg")
    prompt = body.get("prompt", "Describe the visible scene for a blind or low-vision user. Be concise, mention obstacles, and do not guess uncertain details.")
    if not image_b64:
        return jsonify({"error": "Missing image. Start the camera and try again."}), 400
    if mime_type not in ("image/jpeg", "image/png", "image/webp"):
        return jsonify({"error": "Unsupported image type."}), 400
    if len(image_b64) > 7_000_000:
        return jsonify({"error": "Image is too large. Try again with a smaller camera image."}), 413
    try:
        base64.b64decode(image_b64, validate=True)
    except Exception:
        return jsonify({"error": "Image data is not valid base64."}), 400
    answer, error = gemini([
        {"text": prompt},
        {"inline_data": {"mime_type": mime_type, "data": image_b64}}
    ])
    if error:
        return error
    return jsonify({"description": answer})

@app.post("/ask")
def ask():
    body = request.get_json(silent=True) or {}
    question = str(body.get("question", "")).strip()
    if not question:
        return jsonify({"error": "Type a question first."}), 400
    answer, error = gemini([{"text": "Answer clearly and briefly. This is an assistive prototype; never claim to see or know anything not provided. User asks: " + question}])
    if error:
        return error
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
