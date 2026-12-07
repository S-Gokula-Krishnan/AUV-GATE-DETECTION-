"""
gate_measure.py  -  Detect red/green gates with YOLOv8n-seg and measure their size.

Works on PC (best.pt / best.onnx) and on Jetson Nano (best.engine, TensorRT FP16).

Measurements per gate (from the segmentation mask, not just the box):
  * bbox width / height (px)
  * rotated (min-area) rectangle width / height / angle (px, deg)
  * perspective-aware sides from the 4 outer corners:
        top width, bottom width, left height, right height (px)
  * aspect ratio, mask area, centre (px) and horizontal/vertical offset from image centre
  * truncated flag -> gate touches image border (size is then a lower bound)
  * REAL-WORLD size / distance (optional, needs camera focal length in px):
        - if --gate-width/--gate-height (metres) are known  -> estimates DISTANCE
        - if --distance (metres, e.g. from DVL/sonar) is known -> estimates REAL SIZE

Usage examples:
  python gate_measure.py --model runs/gate_seg/yolov8n_seg_640/weights/best.pt --source dataset_clean/test/images
  python gate_measure.py --model best.engine --source 0 --fx 600 --gate-width 1.0 --gate-height 1.0   # live camera
  python gate_measure.py --model best.pt --source img.jpg --fx 600 --distance 2.5
"""
import argparse, json, math, os, sys, time
import cv2
import numpy as np
from ultralytics import YOLO

NAMES = {0: "green gate", 1: "red gate"}
COLORS = {0: (0, 255, 0), 1: (0, 0, 255)}  # BGR


def order_corners(pts):
    """Order four quadrilateral vertices around their perimeter.

    Sorting by x+y and x-y assumes the gate is nearly upright. That can swap
    corners when the camera is rolled or the gate is strongly tilted, producing
    crossed edges and misleading side measurements.
    """
    pts = pts.reshape(-1, 2).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    # Start at the upper-left-most vertex while keeping the perimeter order.
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0).astype(np.float32)


def four_corners(contour):
    """Approximate the outer outline of the gate by a quadrilateral."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_corners(approx)
    return order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))  # fallback


def rectify_quad(image, corners):
    """Warp a complete gate quadrilateral so its four sides appear square-on."""
    src = np.asarray(corners, dtype=np.float32)
    tl, tr, br, bl = src
    width = max(2, int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))))
    height = max(2, int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, transform, (width, height))


def measure(mask, img_w, img_h, cls, conf, cam):
    """mask: HxW uint8 (0/1) at image resolution."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    pts = np.vstack(cnts)  # gate may be split into several pipe pieces -> use all
    x, y, w, h = cv2.boundingRect(pts)
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(pts)
    if rw < rh:  # normalise: width = horizontal-ish side
        rw, rh, ang = rh, rw, ang - 90
    tl, tr, br, bl = four_corners(pts)
    dist = lambda a, b: float(np.linalg.norm(a - b))
    top_w, bot_w = dist(tl, tr), dist(bl, br)
    left_h, right_h = dist(tl, bl), dist(tr, br)
    gw, gh = (top_w + bot_w) / 2, (left_h + right_h) / 2  # perspective-averaged size
    m = 2
    truncated = x <= m or y <= m or x + w >= img_w - m or y + h >= img_h - m
    cx, cy = x + w / 2, y + h / 2
    r = {
        "class_id": int(cls), "class": NAMES.get(int(cls), str(cls)), "confidence": round(float(conf), 3),
        "bbox_xywh_px": [int(x), int(y), int(w), int(h)],
        "center_px": [round(cx, 1), round(cy, 1)],
        "offset_from_center_norm": [round((cx - img_w / 2) / (img_w / 2), 3), round((cy - img_h / 2) / (img_h / 2), 3)],
        "width_px": round(gw, 1), "height_px": round(gh, 1),
        "aspect_w_h": round(gw / gh, 3) if gh > 0 else None,
        "top_width_px": round(top_w, 1), "bottom_width_px": round(bot_w, 1),
        "left_height_px": round(left_h, 1), "right_height_px": round(right_h, 1),
        # left/right height ratio != 1 -> gate is seen at an angle (yaw); >1 means left side is closer
        "perspective_ratio_LR": round(left_h / right_h, 3) if right_h > 0 else None,
        "rotated_rect_px": {"w": round(rw, 1), "h": round(rh, 1), "angle_deg": round(ang, 1)},
        "mask_area_px": int(mask.sum()),
        "truncated": bool(truncated),
        "corners_px": [[round(float(a), 1), round(float(b), 1)] for a, b in (tl, tr, br, bl)],
        "perspective_rectified_px": {"width": round(gw, 1), "height": round(gh, 1)},
    }
    fx, fy = cam.get("fx"), cam.get("fy") or cam.get("fx")
    if fx:
        if cam.get("gate_width") or cam.get("gate_height"):
            ests = []
            if cam.get("gate_height") and gh > 0:
                ests.append(fy * cam["gate_height"] / gh)   # height is more robust to yaw
            if cam.get("gate_width") and gw > 0:
                ests.append(fx * cam["gate_width"] / gw)
            r["distance_m_est"] = round(float(np.median(ests)), 3)
            if cam.get("gate_width") and cam.get("gate_height") and gw > 0 and gh > 0:
                # apparent width shrinks by cos(yaw) relative to height
                ratio = (gw / gh) / (cam["gate_width"] / cam["gate_height"])
                r["yaw_deg_est"] = round(math.degrees(math.acos(min(1.0, ratio))), 1)
        if cam.get("distance"):
            Z = cam["distance"]
            r["real_width_m"] = round(gw * Z / fx, 3)
            r["real_height_m"] = round(gh * Z / fy, 3)
        if truncated:
            r["note"] = "gate cut by image border: size is a lower bound / distance an upper bound"
    return r


def draw(img, r, mask):
    c = COLORS.get(r["class_id"], (255, 255, 0))
    overlay = img.copy()
    overlay[mask.astype(bool)] = c
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)
    cs = np.array(r["corners_px"], np.int32)
    cv2.polylines(img, [cs], True, (255, 255, 0), 2)
    x, y, w, h = r["bbox_xywh_px"]
    txt = f'{r["class"]} {r["confidence"]:.2f}  {r["width_px"]:.0f}x{r["height_px"]:.0f}px'
    if "distance_m_est" in r:
        txt += f' ~{r["distance_m_est"]:.2f}m'
    if "real_width_m" in r:
        txt += f' {r["real_width_m"]:.2f}x{r["real_height_m"]:.2f}m'
    if r["truncated"]:
        txt += " (cut)"
    cv2.putText(img, txt, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(img, txt, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)


def process(result, cam):
    img = result.orig_img.copy()
    H, W = img.shape[:2]
    out = []
    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()
        if masks.shape[1:] != (H, W):
            raise ValueError(
                f"Mask/image size mismatch: masks={masks.shape[1:]}, image={(H, W)}. "
                "Run prediction with retina_masks=True so Ultralytics removes letterbox padding."
            )
        for i, b in enumerate(result.boxes):
            # With retina_masks=True, masks are already mapped back to the original
            # image. Resizing a letterboxed 640x640 mask directly would stretch the
            # padding into non-square camera frames and misalign measured corners.
            mk = (masks[i] > 0.5).astype(np.uint8)
            r = measure(mk, W, H, int(b.cls), float(b.conf), cam)
            if r:
                out.append(r)
                draw(img, r, mk)
    return out, img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".pt / .onnx / .engine")
    ap.add_argument("--source", required=True, help="image, folder, video or camera index (0)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu")
    ap.add_argument("--half", action="store_true", help="FP16 (GPU only)")
    ap.add_argument("--fx", type=float, help="camera focal length in px (from calibration)")
    ap.add_argument("--fy", type=float)
    ap.add_argument("--gate-width", type=float, help="real outer gate width in metres")
    ap.add_argument("--gate-height", type=float, help="real outer gate height in metres")
    ap.add_argument("--distance", type=float, help="known distance to gate in metres (DVL/sonar)")
    ap.add_argument("--save-dir", default="gate_results")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    cam = {"fx": a.fx, "fy": a.fy, "gate_width": a.gate_width, "gate_height": a.gate_height, "distance": a.distance}
    model = YOLO(a.model, task="segment")
    os.makedirs(a.save_dir, exist_ok=True)
    src = int(a.source) if a.source.isdigit() else a.source
    all_res, n, t0 = {}, 0, time.time()
    for res in model.predict(src, imgsz=a.imgsz, conf=a.conf, device=a.device, half=a.half,
                             retina_masks=True, stream=True, verbose=False):
        dets, vis = process(res, cam)
        n += 1
        name = os.path.basename(res.path) if isinstance(src, str) else f"frame_{n:06d}.jpg"
        all_res[name] = dets
        for d in dets:
            print(f'{name}: {d["class"]:10s} conf={d["confidence"]:.2f} size={d["width_px"]:.0f}x{d["height_px"]:.0f}px'
                  + (f' dist~{d["distance_m_est"]}m' if "distance_m_est" in d else "")
                  + (f' real={d["real_width_m"]}x{d["real_height_m"]}m' if "real_width_m" in d else "")
                  + (" [truncated]" if d["truncated"] else ""))
        if isinstance(src, str):
            cv2.imwrite(os.path.join(a.save_dir, os.path.splitext(name)[0] + ".jpg"), vis)
            rectified_dir = os.path.join(a.save_dir, "rectified")
            for i, d in enumerate(dets):
                # A projective warp is valid only when all four gate corners are visible.
                if not d["truncated"]:
                    crop = rectify_quad(res.orig_img, d["corners_px"])
                    if crop is not None and crop.size:
                        os.makedirs(rectified_dir, exist_ok=True)
                        out_name = f"{os.path.splitext(name)[0]}_gate_{i + 1}_rectified.jpg"
                        cv2.imwrite(os.path.join(rectified_dir, out_name), crop)
        if a.show:
            cv2.imshow("gates", vis)
            if cv2.waitKey(1) == 27:
                break
    with open(os.path.join(a.save_dir, "measurements.json"), "w") as f:
        json.dump(all_res, f, indent=1)
    print(f"\n{n} frames, {n / (time.time() - t0):.1f} FPS (incl. measurement). Results -> {a.save_dir}")


if __name__ == "__main__":
    main()
