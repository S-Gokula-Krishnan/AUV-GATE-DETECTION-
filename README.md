# TRITON – Autonomous Underwater Vehicle Gate Detection System

## 1. Project Overview
TRITON is an Autonomous Underwater Vehicle (AUV) vision system designed to detect underwater competition gates, segment gate structures, extract geometric features, and estimate gate dimensions and camera-to-gate distance.

## 2. Problem Statement
Underwater gate detection is challenging due to color attenuation, turbidity, variable lighting, partial occlusions, and perspective distortion. Standard bounding-box detection alone does not provide the precise gate geometry needed for AUV alignment and navigation.

## 3. Project Objectives
- Detect and classify underwater gates (`green gate`, `red gate`) using YOLOv8n instance segmentation.
- Extract gate contours and four-corner quadrilateral geometry using OpenCV.
- Compute pixel dimensions, gate-center coordinates, and perspective-rectified previews.
- Estimate real-world gate dimensions and camera-to-gate distance when camera calibration (`fx`, `fy`) and known gate dimensions or sensor distance are provided.
- Provide a local Flask web interface for image/webcam testing and a Jetson Nano 4GB deployment pipeline via ONNX/TensorRT.

## 4. System Architecture
1. **Input**: Camera feed, video, or static image (`.jpg`, `.png`, `.webp`).
2. **Inference**: `YOLOv8n-Seg` (`gate_yolov8n_seg.pt` / `gate_yolov8n_seg.onnx` / TensorRT `.engine`) produces bounding boxes, class labels, and instance segmentation masks.
3. **Post-Processing (OpenCV)**: Extracts contours from original-image-size masks, orders perimeter quadrilateral corners, computes pixel width/height and gate center, and generates perspective-rectified previews when all four corners are visible.
4. **Measurement**: Converts pixel measurements to approximate real-world dimensions/distance using pinhole camera geometry (`fx`, `fy`, known gate size, or known distance).
5. **Interfaces**:
   - **CLI**: `gate_measure.py` for batch/video/camera inference.
   - **Web App**: `model_v2_updated/app.py` (Flask) for local image upload and browser webcam testing.

## 5. Hardware Requirements
- **Development / Training**: NVIDIA GPU (e.g., RTX 4050) for model training, export, and local benchmarking.
- **Target Edge Deployment**: NVIDIA Jetson Nano Developer Kit (4GB) with a connected USB/CSI underwater camera.

## 6. Software Requirements
- Python 3.x
- `ultralytics`
- `opencv-python-headless`
- `flask>=3.0` (for the local web application)
- **Jetson Nano**: JetPack 4.6.x, TensorRT, and `ultralytics/ultralytics:latest-jetson-jetpack4` Docker image.

## 7. Jetson Nano Developer Kit 4GB Deployment
TensorRT `.engine` files are hardware- and JetPack-specific and must be built directly on the target Jetson Nano:
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
sudo docker pull ultralytics/ultralytics:latest-jetson-jetpack4
sudo docker run -it --ipc=host --runtime=nvidia --device /dev/video0 \
  -v ~/auv:/auv ultralytics/ultralytics:latest-jetson-jetpack4
```
Inside the container, export or convert the ONNX model to FP16 TensorRT:
```bash
cd /auv
yolo export model=jetson_deploy/gate_yolov8n_seg.pt format=engine half=True imgsz=640 device=0
# Or using trtexec:
/usr/src/tensorrt/bin/trtexec \
  --onnx=jetson_deploy/gate_yolov8n_seg.onnx \
  --saveEngine=jetson_deploy/gate_yolov8n_seg.engine --fp16 --workspace=1024
```
> **Note**: Do not blindly install the latest PyTorch, CUDA, TensorRT, or Ultralytics versions on the Jetson Nano; preserve compatibility with the installed JetPack 4.6.x environment.

## 8. YOLOv8n Object Detection
The model detects two gate classes in output order:
- `0`: `green gate`
- `1`: `red gate`

## 9. YOLOv8n-Seg Instance Segmentation
Uses `YOLOv8n-Seg` (static `1x3x640x640` input, ONNX opset 12) to generate pixel-level instance masks for each detected gate, enabling accurate contour extraction even when the gate is tilted or partially occluded.

## 10. OpenCV Image Processing
`gate_measure.py` processes the original-image-size segmentation masks with OpenCV to isolate the gate region, filter contours, and overlay bounding boxes, masks, corners, and measurements.

## 11. Gate Contour and Four-Corner Extraction
In `model_v2_updated`, contours are approximated into perimeter-ordered quadrilateral corners. When all four gate corners are visible, a perspective-rectified preview is generated (geometric image rectification, not a calibrated real-world measurement).

## 12. Pixel Dimension Calculations
Pixel width and pixel height are always computed from the instance mask and extracted gate geometry, without requiring camera calibration.

## 13. Gate-Centre Calculation
The gate center `(cx, cy)` in pixel coordinates is computed from the detected gate geometry to support AUV heading and alignment control.

## 14. Camera Calibration (`fx`, `fy`)
Real-world dimension and distance estimation require underwater camera calibration to obtain focal lengths `fx` and `fy` in pixels.

## 15. Camera-to-Gate Distance Estimation
Using pinhole camera geometry, approximate distance or real-world gate dimensions are estimated when `--fx` (and optionally `--fy`), `--gate-width`, `--gate-height`, or a known sensor distance are provided. Measurements are estimates and are less reliable when a gate is cut off at the image edge.

## 16. Installation Instructions
For local development/testing:
```bash
python -m pip install -r requirements.txt
```
For Jetson Nano deployment, follow Section 7 using the JetPack 4.6.x Docker workflow.

## 17. Running the Application
### Local Flask Web App (`model_v2_updated/app.py`)
```bash
cd "auv dataset/model_v2_updated"
python app.py
```
Open `http://127.0.0.1:5000` in your browser to upload images (JPG, PNG, WebP) or use **Start webcam** for live browser-based inference.

### CLI Measurement Script (`gate_measure.py`)
```bash
python3 gate_measure.py --model jetson_deploy/gate_yolov8n_seg.engine --source 0 --half \
  --fx <focal_length_pixels> --gate-width <gate_width_metres> --gate-height <gate_height_metres>
```

## 18. Model Evaluation Metrics
Evaluated on a held-out test set of **194 images** (from `jetson_deploy/MODEL_INFO.txt`):
- **Box mAP@50**: `0.912`
- **Box mAP@50-95**: `0.862`
- **Mask mAP@50**: `0.818`
- **Mask mAP@50-95**: `0.647`

## 19. RTX 4050 Development Benchmark vs. Jetson Performance
- **RTX 4050 (Development)**: Used for training, ONNX export, and local Flask/CLI testing.
- **Jetson Nano 4GB (Target Edge)**: Target deployment platform using FP16 TensorRT (`.engine`). Live underwater FPS and latency benchmarks on the Jetson Nano hardware are **not yet recorded** and should be measured on-device after building the TensorRT engine.

## 20. Current Limitations and Future Improvements
### Tested Features
- YOLOv8n-Seg training and evaluation on 194 held-out test images.
- ONNX (opset 12) export and local Python/Flask inference (`app.py`, `gate_measure.py`).
- Pixel dimension, gate-center, and four-corner perspective-rectified preview generation.

### Planned / Unverified Features
- On-device TensorRT `.engine` benchmarking on Jetson Nano 4GB.
- Underwater camera calibration (`fx`, `fy`) in the target pool/environment.
- Closed-loop integration with AUV thruster/navigation control.
