# Deploying the gate model on Jetson Nano

## What is included

- `jetson_deploy/gate_yolov8n_seg.onnx`: static 640x640 ONNX, opset 12. Convert this to a TensorRT engine on the Nano.
- `jetson_deploy/gate_yolov8n_seg.pt`: PyTorch fallback or re-export source.
- `gate_measure.py`: gate detection, instance masks, and pixel-size measurement.
- `jetson_deploy/MODEL_INFO.txt`: classes, test scores, and deployment notes.

Keep the folder layout when extracting the ZIP into `~/auv`:

```text
~/auv/gate_measure.py
~/auv/jetson_deploy/gate_yolov8n_seg.onnx
~/auv/jetson_deploy/gate_yolov8n_seg.pt
```

## Build the TensorRT engine on the Nano

TensorRT engines depend on the JetPack and TensorRT versions, so create the `.engine` file on the target Nano.

The Nano uses JetPack 4.6.x. The provided Docker workflow uses the JetPack 4 Ultralytics image:

```bash
# On the Nano host, after extracting the ZIP into ~/auv
sudo nvpmodel -m 0
sudo jetson_clocks
sudo docker pull ultralytics/ultralytics:latest-jetson-jetpack4
sudo docker run -it --ipc=host --runtime=nvidia --device /dev/video0 \
  -v ~/auv:/auv ultralytics/ultralytics:latest-jetson-jetpack4
```

Inside the container:

```bash
cd /auv
yolo export model=jetson_deploy/gate_yolov8n_seg.pt format=engine half=True imgsz=640 device=0
python3 gate_measure.py --model jetson_deploy/gate_yolov8n_seg.engine --source 0 --half \
  --fx <focal_length_pixels> --gate-width <gate_width_metres> --gate-height <gate_height_metres>
```

Or convert the ONNX file directly on the Nano:

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=jetson_deploy/gate_yolov8n_seg.onnx \
  --saveEngine=jetson_deploy/gate_yolov8n_seg.engine --fp16 --workspace=1024
```

## Measurement setup

The script always reports pixel width and height from the instance mask. For real-world dimensions or distance, calibrate the AUV camera underwater and provide a known gate size or a measured distance from a sensor. Measurements are estimates and can be less reliable when a gate is cut off at the image edge.
