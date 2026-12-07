"""Train YOLOv8n-seg for red/green gate segmentation (Jetson Nano target) and export ONNX.

Segmentation (not plain detection) is used because the pixel mask of the pipe gives
the gate's real outline -> accurate width/height/corner measurement in gate_measure.py.
"""
import argparse, os, shutil
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    model = YOLO("yolov8n-seg.pt")  # COCO-pretrained nano segmentation model (3.4M params)
    model.train(
        data=os.path.join(HERE, "dataset_clean", "data.yaml"),
        epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=0,
        project=os.path.join(HERE, "runs", "gate_seg"), name=f"yolov8n_seg_{a.imgsz}", exist_ok=True,
        patience=40, cos_lr=True, close_mosaic=15, seed=0,
        # augmentations tuned for underwater gates: keep hue shift small so red/green never swap
        hsv_h=0.01, hsv_s=0.6, hsv_v=0.4, degrees=5.0, translate=0.1, scale=0.5,
        fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.0,
        overlap_mask=True, mask_ratio=4, plots=True,
    )

    run = os.path.join(HERE, "runs", "gate_seg", f"yolov8n_seg_{a.imgsz}", "weights")
    best = YOLO(os.path.join(run, "best.pt"))
    for split in ("val", "test"):
        m = best.val(data=os.path.join(HERE, "dataset_clean", "data.yaml"), split=split, imgsz=a.imgsz,
                     project=os.path.join(HERE, "runs", "gate_seg"), name=f"eval_{split}", exist_ok=True, plots=True)
        print(f"[{split}] box mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f} | "
              f"mask mAP50={m.seg.map50:.3f} mAP50-95={m.seg.map:.3f}")

    # ONNX for Jetson Nano (JetPack 4.6 / TensorRT 8.2): static shape, opset 12, simplified.
    onnx = best.export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True, dynamic=False)
    dst = os.path.join(HERE, "jetson_deploy")
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(onnx, os.path.join(dst, "gate_yolov8n_seg.onnx"))
    shutil.copy2(os.path.join(run, "best.pt"), os.path.join(dst, "gate_yolov8n_seg.pt"))
    print("Exported:", onnx)
