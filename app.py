import os
import io
import base64
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify
from google import genai
from ai_edge_litert.interpreter import Interpreter

app = Flask(__name__)

# Load lightweight TFLite model (uses very little RAM on Render)
MODEL_PATH = "deepfake_model.tflite"
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def pil_to_base64(img_pil):
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def get_gemini_report(label, confidence):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "Add GEMINI_API_KEY in Render Environment Variables to enable the AI forensic summary."
    try:
        client = genai.Client(api_key=api_key)
        prompt = f"""You are a digital forensics expert. A Deepfake detection model (EfficientNetB0) analyzed a face image and predicted:
- Result: {label}
- Confidence: {confidence:.1f}%

Write a concise, professional 3-sentence forensic summary explaining what this result typically indicates (facial blending, lighting, or artifact consistency) and one recommended verification step."""
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Forensic summary unavailable: {e}"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    image = Image.open(file.stream).convert("RGB")
    img_resized = image.resize((224, 224))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    # Run fast TFLite prediction
    interpreter.set_tensor(input_details[0]["index"], img_array)
    interpreter.invoke()
    pred = float(interpreter.get_tensor(output_details[0]["index"])[0][0])

    if pred >= 0.5:
        label = "REAL"
        confidence = round(pred * 100, 2)
    else:
        label = "FAKE / MANIPULATED"
        confidence = round((1 - pred) * 100, 2)

    face_b64 = pil_to_base64(img_resized)
    report = get_gemini_report(label, confidence)

    return jsonify({
        "label": label,
        "confidence": confidence,
        "face_img": face_b64,
        "heatmap_img": face_b64,
        "report": report
    })

if __name__ == "__main__":
    app.run(debug=True)
