import base64
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request
from ultralytics import YOLO

from gate_measure import process


MODEL_PATH = Path(__file__).parent / "jetson_deploy" / "gate_yolov8n_seg.pt"
IMAGE_SIZES = (320, 480, 640, 800, 1024)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AUV gate detector</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; background: #101820; color: #eef4f7; }
    body { margin: 0; }
    main { max-width: 1100px; margin: 0 auto; padding: 32px 20px; }
    h1 { margin-bottom: 6px; }
    .muted { color: #a9bac5; }
    form, .panel { background: #1b2933; border: 1px solid #344651; border-radius: 12px; padding: 20px; }
    form { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 16px; }
    label { display: grid; gap: 6px; font-size: .92rem; }
    input, select, button { box-sizing: border-box; width: 100%; padding: 10px; border: 1px solid #526773; border-radius: 7px; background: #101820; color: inherit; }
    input[type=file] { grid-column: 1 / -1; }
    button { grid-column: 1 / -1; border: 0; background: #087e8b; font-weight: 700; cursor: pointer; }
    button:hover { background: #0995a3; }
    .error { margin: 18px 0; padding: 12px; border-radius: 7px; background: #542d31; color: #ffd9d9; }
    .summary, .images { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin: 20px 0; }
    .metric { font-size: 1.5rem; font-weight: 700; }
    img { display: block; width: 100%; height: auto; border-radius: 8px; }
    .image-card { min-width: 0; }
    .camera-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-top: 16px; }
    .camera-grid video, .camera-grid img { display: block; width: 100%; min-height: 180px; background: #101820; border-radius: 8px; object-fit: contain; }
    .camera-controls { display: flex; gap: 10px; margin-top: 14px; }
    .camera-controls button { border: 0; background: #087e8b; font-weight: 700; cursor: pointer; }
    .camera-controls button:disabled { opacity: .5; cursor: not-allowed; }
    #camera-results { white-space: pre-wrap; }
    table { width: 100%; border-collapse: collapse; margin: 18px 0; }
    th, td { padding: 10px; text-align: left; border-bottom: 1px solid #344651; }
    .table-wrap { overflow-x: auto; }
    a { color: #72d6e0; }
    @media (max-width: 600px) { main { padding: 20px 12px; } form { padding: 14px; } }
  </style>
</head>
<body>
<main>
  <h1>AUV gate detector</h1>
  <p class="muted">Detect red and green gates, inspect pixel dimensions, and optionally estimate real-world size or distance.</p>
  {% if error %}<div class="error" role="alert">{{ error }}</div>{% endif %}
  <form method="post" enctype="multipart/form-data">
    <label>Image (JPG, PNG, or WebP)
      <input type="file" name="image" accept=".jpg,.jpeg,.png,.webp" required>
    </label>
    <label>Confidence threshold
      <input type="number" name="confidence" min="0.05" max="0.95" step="0.05" value="{{ values.confidence }}" required>
    </label>
    <label>Inference image size
      <select name="image_size">
        {% for size in image_sizes %}
        <option value="{{ size }}" {% if values.image_size == size|string %}selected{% endif %}>{{ size }} × {{ size }}</option>
        {% endfor %}
      </select>
    </label>
    <label>Camera focal length fx (px)
      <input type="number" name="fx" min="0" step="any" value="{{ values.fx }}">
    </label>
    <label>Camera focal length fy (px)
      <input type="number" name="fy" min="0" step="any" value="{{ values.fy }}">
    </label>
    <label>Known gate width (m)
      <input type="number" name="gate_width" min="0" step="any" value="{{ values.gate_width }}">
    </label>
    <label>Known gate height (m)
      <input type="number" name="gate_height" min="0" step="any" value="{{ values.gate_height }}">
    </label>
    <label>Known distance to gate (m)
      <input type="number" name="distance" min="0" step="any" value="{{ values.distance }}">
    </label>
    <button type="submit">Run detection</button>
  </form>

  <section class="panel" style="margin-top: 20px">
    <h2>Live webcam</h2>
    <p class="muted">Allow camera access when your browser asks. The camera stays in this browser; frames are sent to this local server for detection. Change confidence and measurement settings in the form above.</p>
    <div class="camera-controls">
      <button type="button" id="start-camera">Start webcam</button>
      <button type="button" id="stop-camera" disabled>Stop webcam</button>
    </div>
    <p id="camera-status" class="muted" role="status">Webcam is stopped.</p>
    <div class="camera-grid">
      <div><h3>Camera</h3><video id="camera-video" autoplay playsinline muted></video></div>
      <div><h3>Detection</h3><img id="camera-annotated" alt="Latest webcam frame with gate detections"></div>
    </div>
    <p id="camera-results" class="muted" aria-live="polite"></p>
  </section>

  {% if result %}
  <section class="panel" style="margin-top: 20px">
    <h2>{{ result.filename }}</h2>
    <div class="summary">
      <div><div class="muted">Total gates</div><div class="metric">{{ result.detections|length }}</div></div>
      <div><div class="muted">Green gates</div><div class="metric">{{ result.green_count }}</div></div>
      <div><div class="muted">Red gates</div><div class="metric">{{ result.red_count }}</div></div>
    </div>
    <div class="images">
      <div class="image-card"><h3>Uploaded image</h3><img src="data:image/jpeg;base64,{{ result.original_image }}" alt="Uploaded image"></div>
      <div class="image-card"><h3>Detections and masks</h3><img src="data:image/jpeg;base64,{{ result.annotated_image }}" alt="Image annotated with gate detections"></div>
    </div>
    {% if result.detections %}
    <div class="table-wrap">
      <table>
        <thead><tr><th>Gate</th><th>Confidence</th><th>Width (px)</th><th>Height (px)</th><th>Center (px)</th><th>Truncated</th><th>Distance (m)</th><th>Real size (m)</th></tr></thead>
        <tbody>
        {% for d in result.detections %}
          <tr>
            <td>{{ d["class"] }}</td><td>{{ d["confidence"] }}</td>
            <td>{{ d["width_px"] }}</td><td>{{ d["height_px"] }}</td>
            <td>{{ d["center_px"] }}</td><td>{{ d["truncated"] }}</td>
            <td>{{ d.get("distance_m_est", "Not provided") }}</td>
            <td>{% if "real_width_m" in d %}{{ d["real_width_m"] }} x {{ d["real_height_m"] }}{% else %}Not provided{% endif %}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
    </div>
    {% else %}
      <p class="muted">No gates were detected at the selected confidence threshold.</p>
    {% endif %}
    <a download="gate_measurements.json" href="data:application/json;base64,{{ result.measurements_json }}">Download measurements (JSON)</a>
  </section>
  {% endif %}
  <p class="muted">Pixel measurements do not need calibration. Real-world estimates require camera focal length and a known gate size or distance.</p>
</main>
<script>
(() => {
  const settingsForm = document.querySelector("form");
  const video = document.getElementById("camera-video");
  const annotated = document.getElementById("camera-annotated");
  const status = document.getElementById("camera-status");
  const results = document.getElementById("camera-results");
  const startButton = document.getElementById("start-camera");
  const stopButton = document.getElementById("stop-camera");
  const canvas = document.createElement("canvas");
  let stream = null;
  let running = false;

  function stopCamera() {
    running = false;
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
    }
    video.srcObject = null;
    startButton.disabled = false;
    stopButton.disabled = true;
    status.textContent = "Webcam is stopped.";
  }

  async function processFrames() {
    while (running) {
      if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const context = canvas.getContext("2d");
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const frame = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
        if (!frame) {
          status.textContent = "Could not capture a webcam frame.";
          await new Promise((resolve) => setTimeout(resolve, 500));
          continue;
        }

        const payload = new FormData();
        payload.append("frame", frame, "webcam.jpg");
        for (const name of ["confidence", "image_size", "fx", "fy", "gate_width", "gate_height", "distance"]) {
          payload.append(name, settingsForm.elements[name].value);
        }

        try {
          status.textContent = "Analyzing webcam frame...";
          const response = await fetch("/api/detect", { method: "POST", body: payload });
          const data = await response.json();
          if (!response.ok) throw new Error(data.error || "Detection request failed.");
          annotated.src = `data:image/jpeg;base64,${data.annotated_image}`;
          results.textContent = data.detections.length
            ? data.detections.map((d) => `${d.class} | confidence ${d.confidence} | ${d.width_px} x ${d.height_px} px${d.distance_m_est === undefined ? "" : ` | ~${d.distance_m_est} m`}`).join("\\n")
            : "No gates detected in the latest frame.";
          status.textContent = `Analyzed ${data.detections.length} gate(s).`;
        } catch (error) {
          status.textContent = error.message || "Could not analyze the webcam frame.";
          await new Promise((resolve) => setTimeout(resolve, 500));
        }
      }
      await new Promise((resolve) => setTimeout(resolve, 150));
    }
  }

  startButton.addEventListener("click", async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      status.textContent = "This browser does not support webcam access.";
      return;
    }
    startButton.disabled = true;
    status.textContent = "Waiting for camera permission...";
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } }
      });
      video.srcObject = stream;
      await video.play();
      running = true;
      stopButton.disabled = false;
      status.textContent = "Webcam is running.";
      processFrames();
    } catch (error) {
      stopCamera();
      status.textContent = error.message || "Could not open the webcam.";
    }
  });
  stopButton.addEventListener("click", stopCamera);
  window.addEventListener("pagehide", stopCamera);
})();
</script>
</body>
</html>
"""

DEFAULT_VALUES = {
    "confidence": "0.4",
    "image_size": "640",
    "fx": "",
    "fy": "",
    "gate_width": "",
    "gate_height": "",
    "distance": "",
}


@lru_cache(maxsize=1)
def load_model():
    return YOLO(str(MODEL_PATH), task="segment")


def parse_optional_number(values, key, label):
    raw_value = values.get(key, "").strip()
    if not raw_value:
        return None
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite, non-negative number.")
    return value or None


def parse_settings(values):
    confidence = float(values["confidence"])
    if not math.isfinite(confidence) or not 0.05 <= confidence <= 0.95:
        raise ValueError("Confidence must be between 0.05 and 0.95.")
    image_size = int(values["image_size"])
    if image_size not in IMAGE_SIZES:
        raise ValueError("Choose one of the listed inference image sizes.")
    cam = {
        "fx": parse_optional_number(values, "fx", "fx"),
        "fy": parse_optional_number(values, "fy", "fy"),
        "gate_width": parse_optional_number(values, "gate_width", "Gate width"),
        "gate_height": parse_optional_number(values, "gate_height", "Gate height"),
        "distance": parse_optional_number(values, "distance", "Distance"),
    }
    return confidence, image_size, cam


def run_inference(image, confidence, image_size, cam):
    predictions = load_model().predict(
        source=image,
        imgsz=image_size,
        conf=confidence,
        retina_masks=True,
        verbose=False,
    )
    detections, annotated = process(predictions[0], cam)
    encoded, buffer = cv2.imencode(".jpg", annotated)
    if not encoded:
        raise RuntimeError("Could not encode the analyzed image for display.")
    return detections, base64.b64encode(buffer).decode("ascii")


def render_page(values=None, result=None, error=None, status=200):
    page = render_template_string(
        PAGE,
        values=values or DEFAULT_VALUES,
        result=result,
        error=error,
        image_sizes=IMAGE_SIZES,
    )
    return page, status


@app.get("/")
def index():
    return render_page()


@app.post("/")
def detect():
    values = {key: request.form.get(key, default) for key, default in DEFAULT_VALUES.items()}
    image_file = request.files.get("image")
    if image_file is None or not image_file.filename:
        return render_page(values, error="Choose an image file to analyze.", status=400)
    if Path(image_file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        return render_page(values, error="Upload a JPG, PNG, or WebP image.", status=400)

    try:
        confidence, image_size, cam = parse_settings(values)
    except ValueError as exc:
        return render_page(values, error=str(exc), status=400)

    image_bytes = image_file.read()
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return render_page(values, error="The uploaded file could not be decoded as an image.", status=400)
    if not MODEL_PATH.is_file():
        return render_page(values, error=f"Model weights were not found: {MODEL_PATH}", status=500)

    original_ok, original_buffer = cv2.imencode(".jpg", image)
    if not original_ok:
        raise RuntimeError("Could not encode the uploaded image for display.")
    detections, annotated_image = run_inference(image, confidence, image_size, cam)

    filename = Path(image_file.filename).name
    measurements = json.dumps({filename: detections}, indent=2).encode("utf-8")
    result = {
        "filename": filename,
        "detections": detections,
        "green_count": sum(d["class"] == "green gate" for d in detections),
        "red_count": sum(d["class"] == "red gate" for d in detections),
        "original_image": base64.b64encode(original_buffer).decode("ascii"),
        "annotated_image": annotated_image,
        "measurements_json": base64.b64encode(measurements).decode("ascii"),
    }
    return render_page(values, result=result)


@app.post("/api/detect")
def detect_frame():
    values = {key: request.form.get(key, default) for key, default in DEFAULT_VALUES.items()}
    frame_file = request.files.get("frame")
    if frame_file is None:
        return jsonify(error="No webcam frame was provided."), 400
    try:
        confidence, image_size, cam = parse_settings(values)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    frame = cv2.imdecode(np.frombuffer(frame_file.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error="The webcam frame could not be decoded."), 400
    if not MODEL_PATH.is_file():
        return jsonify(error=f"Model weights were not found: {MODEL_PATH}"), 500

    detections, annotated_image = run_inference(frame, confidence, image_size, cam)
    return jsonify(detections=detections, annotated_image=annotated_image)


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
