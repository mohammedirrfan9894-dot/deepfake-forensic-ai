import base64, gc, io, json, logging, os, threading, time
import cv2, numpy as np, requests
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

cv2.setNumThreads(1)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
LOCK = threading.Lock()
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
NET = Interpreter(model_path="deepfake_model.tflite", num_threads=1)
NET.allocate_tensors()
IN = NET.get_input_details()[0]["index"]
OUTS = NET.get_output_details()
PROB = next(o["index"] for o in OUTS if np.prod(o["shape"]) == 1)
CAM = next(o["index"] for o in OUTS if np.prod(o["shape"]) > 1)
try:
    with open("model_config.json") as f:
        THR = json.load(f)["threshold"]
except (OSError, KeyError, ValueError):
    THR = 0.5

def crop_face(img):  # must match train_colab.py
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(g, 1.1, 5, minSize=(60, 60))
    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        m = int(0.3 * max(w, h))
        crop = img[max(0, y-m):y+h+m, max(0, x-m):x+w+m]
    else:
        s = min(img.shape[:2]); y, x = (img.shape[0]-s)//2, (img.shape[1]-s)//2
        crop = img[y:y+s, x:x+s]
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA), len(faces) > 0

def data_url(bgr):
    jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()

def gemini(face_url, label, p):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return "AI summary unavailable: GEMINI_API_KEY is not set."
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    prompt = (f"A classifier rated this face {label} (fake probability {p:.0%}). In under 80 words, "
              "describe visible cues worth checking. Do not claim certainty or invent artifacts.")
    body = {"contents": [{"parts": [{"text": prompt}, {"inline_data": {
                "mime_type": "image/jpeg", "data": face_url.split(",")[1]}}]}],
            "generationConfig": {"maxOutputTokens": 400, "thinkingConfig": {"thinkingLevel": "minimal"}}}
    try:
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                          headers={"x-goog-api-key": key}, json=body, timeout=(3, 12))
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        app.logger.warning("Gemini failed: %s", e)
        return "AI summary unavailable right now. The model verdict above is still valid output."

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/health")
def health():
    return jsonify(ok=True)

@app.errorhandler(413)
def too_big(_):
    return jsonify(error="File is larger than 5 MB."), 413

@app.post("/analyze")
def analyze():
    start = time.time()
    file = request.files.get("image")
    if not file:
        return jsonify(error="No image received."), 400
    if not LOCK.acquire(timeout=20):
        return jsonify(error="Server is busy. Try again in a few seconds."), 503
    img = face = x = cam = heat = None
    try:
        try:
            pil = Image.open(io.BytesIO(file.read()))
            if pil.width * pil.height > 12_000_000:
                return jsonify(error="Image dimensions are too large."), 400
            pil = ImageOps.exif_transpose(pil).convert("RGB")
            pil.thumbnail((640, 640))
        except Exception:
            return jsonify(error="Not a readable image (use JPG, PNG or WebP)."), 400
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        face, found = crop_face(img)
        x = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32)[None]
        NET.set_tensor(IN, x); NET.invoke()
        p = float(NET.get_tensor(PROB).ravel()[0])
        cam = NET.get_tensor(CAM).squeeze()
        cam = np.maximum(cam if p >= THR else -cam, 0)  # evidence for the shown verdict
        cam = cv2.resize(cam / (cam.max() + 1e-8), (224, 224))
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        label = "FAKE" if p >= THR else "REAL"
        face_url = data_url(face)
        heat_url = data_url(cv2.addWeighted(face, 0.6, heat, 0.4, 0))
    except Exception as e:
        app.logger.exception("Analysis failed")
        return jsonify(error=f"Analysis failed: {type(e).__name__}"), 500
    finally:
        del img, face, x, cam, heat
        gc.collect()
        LOCK.release()
    risk = "HIGH" if p >= max(0.7, THR) else "MEDIUM" if p >= min(0.35, THR) else "LOW"
    return jsonify(verdict=label, fake_probability=p, confidence=p if label == "FAKE" else 1-p,
                   risk=risk, face_found=found, heatmap=heat_url, summary=gemini(face_url, label, p),
                   ms=int((time.time()-start)*1000))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(port=int(os.getenv("PORT", 5000)))
