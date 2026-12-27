import os
import io
import base64
import numpy as np
import tensorflow as tf
import matplotlib.cm as cm
from PIL import Image
from flask import Flask, render_template, request, jsonify
from google import genai

app = Flask(__name__)

# 1. Load the trained EfficientNetB0 model once when the server starts
MODEL_PATH = "deepfake_efficientnet.keras"
model = tf.keras.models.load_model(MODEL_PATH)

def pil_to_base64(img_pil):
    """Converts a PIL Image into a base64 string so HTML can display it."""
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="efficientnetb0"):
    """Generates a Grad-CAM heatmap showing which pixels influenced the prediction."""
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(img_pil, heatmap):
    """Overlays the heatmap on top of the original image using pure PIL (no cv2)."""
    img = img_pil.resize((224, 224)).convert("RGB")
    heatmap = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = np.uint8(255 * jet_colors[heatmap])
    jet_img = Image.fromarray(jet_heatmap).resize((224, 224))
    return Image.blend(img, jet_img, alpha=0.4)

def get_gemini_report(label, confidence):
    """Calls Gemini API to generate a short forensic explanation."""
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "Add your GEMINI_API_KEY environment variable to enable the AI forensic summary."
    try:
        client = genai.Client(api_key=api_key)
        prompt = f"""You are a digital forensics expert. A Deepfake detection model (EfficientNetB0) analyzed a face image and predicted:
- Result: {label}
- Confidence: {confidence:.1f}%

Write a concise, professional 3-sentence forensic summary explaining what this result typically indicates (facial blending, lighting, or artifact consistency) and one recommended verification step."""
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Forensic summary unavailable: {e}"

@app.route("/")
def home():
    """Serves the main HTML page."""
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    """Receives the uploaded image, runs prediction + Grad-CAM + Gemini, returns JSON."""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # 2. Read & preprocess image directly with PIL
    image = Image.open(file.stream).convert("RGB")
    img_resized = image.resize((224, 224))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    # 3. Run ML Prediction
    pred = float(model.predict(img_array)[0][0])
    if pred >= 0.5:
        label = "REAL"
        confidence = round(pred * 100, 2)
    else:
        label = "FAKE / MANIPULATED"
        confidence = round((1 - pred) * 100, 2)

    # 4. Generate Grad-CAM Heatmap (falls back to original image if layer lookup fails)
    try:
        heatmap = make_gradcam_heatmap(img_array, model)
        cam_img = overlay_heatmap(img_resized, heatmap)
        cam_b64 = pil_to_base64(cam_img)
    except Exception:
        cam_b64 = pil_to_base64(img_resized)

    face_b64 = pil_to_base64(img_resized)

    # 5. Get Gemini Forensic Report
    report = get_gemini_report(label, confidence)

    return jsonify({
        "label": label,
        "confidence": confidence,
        "face_img": face_b64,
        "heatmap_img": cam_b64,
        "report": report
    })

if __name__ == "__main__":
    app.run(debug=True)