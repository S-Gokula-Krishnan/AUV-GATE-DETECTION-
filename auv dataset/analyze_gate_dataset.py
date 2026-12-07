"""Measure YOLO segmentation labels and mark gate instances touching image borders."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


NAMES = {0: "green gate", 1: "red gate"}
COLORS = {0: (30, 220, 30), 1: (40, 50, 235)}  # BGR
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_polygon(line, width, height):
    fields = line.split()
    if len(fields) < 7 or (len(fields) - 1) % 2:
        return None
    try:
        cls = int(float(fields[0]))
        xy = np.asarray([float(v) for v in fields[1:]], dtype=np.float32).reshape(-1, 2)
    except (ValueError, OverflowError):
        return None
    if cls not in NAMES or not np.isfinite(xy).all():
        return None
    xy[:, 0] = np.clip(xy[:, 0], 0, 1) * (width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, 1) * (height - 1)
    return cls, xy


def analyze_instance(cls, points, width, height, tolerance=2):
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    bw, bh = float(x1 - x0), float(y1 - y0)
    contour = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
    area = abs(float(cv2.contourArea(contour)))
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(cv2.convexHull(contour))
    major, minor = max(float(rw), float(rh)), min(float(rw), float(rh))
    major_angle = float(angle + (90 if rw < rh else 0))
    cut = []
    if x0 <= tolerance:
        cut.append("left")
    if x1 >= width - 1 - tolerance:
        cut.append("right")
    if y0 <= tolerance:
        cut.append("top")
    if y1 >= height - 1 - tolerance:
        cut.append("bottom")
    return {
        "class_id": cls,
        "class": NAMES[cls],
        "bbox_x_px": round(float(x0), 1),
        "bbox_y_px": round(float(y0), 1),
        "bbox_width_px": round(bw, 1),
        "bbox_height_px": round(bh, 1),
        "length_px_major_axis": round(major, 1),
        "breadth_px_minor_axis": round(minor, 1),
        "major_axis_angle_deg": round(major_angle, 1),
        "rot_center_x_px": round(float(cx), 1),
        "rot_center_y_px": round(float(cy), 1),
        "aspect_ratio_bbox": round(max(bw, bh) / max(1e-6, min(bw, bh)), 3),
        "polygon_area_px2": round(area, 1),
        "cut_sides": ",".join(cut),
        "edge_cut": bool(cut),
        "points": points,
    }


def draw_instances(image, rows):
    overlay = image.copy()
    labels = []
    h, w = image.shape[:2]
    for index, row in enumerate(rows, 1):
        pts = np.rint(row["points"]).astype(np.int32).reshape(-1, 1, 2)
        color = COLORS[row["class_id"]]
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(image, [pts], True, color, 2, cv2.LINE_AA)
        x, y = int(row["bbox_x_px"]), int(row["bbox_y_px"])
        cut = row["cut_sides"]
        tag = f'{index} {row["class"]} {row["bbox_width_px"]:.0f}x{row["bbox_height_px"]:.0f}px'
        if cut:
            tag += f' CUT:{cut}'
        labels.append((x, y, tag, color, bool(cut)))
    cv2.addWeighted(overlay, 0.22, image, 0.78, 0, image)
    # Border highlights identify exactly which sides touch the frame.
    for row in rows:
        if not row["edge_cut"]:
            continue
        flags = set(row["cut_sides"].split(","))
        edge_color = (0, 200, 255)
        if "left" in flags:
            cv2.line(image, (0, 0), (0, h - 1), edge_color, 4)
        if "right" in flags:
            cv2.line(image, (w - 1, 0), (w - 1, h - 1), edge_color, 4)
        if "top" in flags:
            cv2.line(image, (0, 0), (w - 1, 0), edge_color, 4)
        if "bottom" in flags:
            cv2.line(image, (0, h - 1), (w - 1, h - 1), edge_color, 4)
    for index, (x, y, tag, color, clipped) in enumerate(labels):
        text_color = (0, 200, 255) if clipped else color
        ty = min(h - 4, max(16, y + 16 + (index % 3) * 14))
        cv2.putText(image, tag, (min(x, w - 5), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(image, tag, (min(x, w - 5), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, text_color, 1, cv2.LINE_AA)
    return image


def stats_for(rows):
    if not rows:
        return {"instances": 0, "edge_cut_instances": 0}
    vals = lambda k: [float(r[k]) for r in rows]
    return {
        "instances": len(rows),
        "edge_cut_instances": sum(r["edge_cut"] for r in rows),
        "edge_cut_percent": round(100 * sum(r["edge_cut"] for r in rows) / len(rows), 2),
        "mean_bbox_width_px": round(float(np.mean(vals("bbox_width_px"))), 2),
        "median_bbox_width_px": round(float(np.median(vals("bbox_width_px"))), 2),
        "mean_bbox_height_px": round(float(np.mean(vals("bbox_height_px"))), 2),
        "median_bbox_height_px": round(float(np.median(vals("bbox_height_px"))), 2),
        "mean_major_axis_px": round(float(np.mean(vals("length_px_major_axis"))), 2),
        "mean_minor_axis_px": round(float(np.mean(vals("breadth_px_minor_axis"))), 2),
        "cut_sides": dict(Counter(side for r in rows for side in r["cut_sides"].split(",") if side)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="dataset_clean", help="Dataset folder containing train/valid/test")
    ap.add_argument("--output", default="dataset_shape_analysis", help="Folder for CSV, JSON and drawings")
    ap.add_argument("--border-tolerance", type=int, default=2, help="Pixels from image edge counted as touching")
    args = ap.parse_args()
    dataset, output = Path(args.dataset), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    instance_rows, image_rows, split_rows, gallery_candidates = [], [], defaultdict(list), []
    total_images = 0

    for split in ("train", "valid", "test"):
        images_dir = dataset / split / "images"
        labels_dir = dataset / split / "labels"
        if not images_dir.exists():
            continue
        dest_dir = output / "annotated" / split
        dest_dir.mkdir(parents=True, exist_ok=True)
        for image_path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            total_images += 1
            h, w = image.shape[:2]
            label_path = labels_dir / f"{image_path.stem}.txt"
            objects = []
            if label_path.exists():
                for line_no, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
                    if not line.strip():
                        continue
                    parsed = parse_polygon(line, w, h)
                    if parsed is None:
                        continue
                    cls, points = parsed
                    row = analyze_instance(cls, points, w, h, max(0, args.border_tolerance))
                    row.update({"split": split, "image": image_path.name, "instance_id": len(objects) + 1,
                                "image_width_px": w, "image_height_px": h, "label_line": line_no})
                    objects.append(row)
                    instance_rows.append(row)
                    split_rows[(split, row["class"])].append(row)
                    if row["edge_cut"]:
                        gallery_candidates.append((row["polygon_area_px2"], image_path, row.copy()))
            image_rows.append({"split": split, "image": image_path.name, "image_width_px": w,
                               "image_height_px": h, "instance_count": len(objects),
                               "edge_cut_instance_count": sum(r["edge_cut"] for r in objects)})
            annotated = draw_instances(image.copy(), objects)
            cv2.imwrite(str(dest_dir / image_path.name), annotated)

    fieldnames = ["split", "image", "instance_id", "class_id", "class", "image_width_px", "image_height_px",
                  "bbox_x_px", "bbox_y_px", "bbox_width_px", "bbox_height_px", "length_px_major_axis",
                  "breadth_px_minor_axis", "major_axis_angle_deg", "rot_center_x_px", "rot_center_y_px",
                  "aspect_ratio_bbox", "polygon_area_px2",
                  "edge_cut", "cut_sides", "label_line"]
    with (output / "instance_measurements.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(instance_rows)
    with (output / "image_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(image_rows[0]) if image_rows else [])
        if image_rows:
            writer.writeheader()
            writer.writerows(image_rows)

    summary = {
        "source": "ground-truth YOLO segmentation polygons",
        "border_tolerance_px": max(0, args.border_tolerance),
        "images_analyzed": total_images,
        "instances_analyzed": len(instance_rows),
        "edge_cut_instances": sum(r["edge_cut"] for r in instance_rows),
        "edge_cut_percent": round(100 * sum(r["edge_cut"] for r in instance_rows) / max(1, len(instance_rows)), 2),
        "by_split_and_class": {f"{s} / {c}": stats_for(rows) for (s, c), rows in sorted(split_rows.items())},
        "measurement_note": "Lengths are visible pixel extents from the annotated polygons. For edge-cut instances they are lower bounds, not full gate sizes.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Make a compact comparison sheet of up to 24 clipped annotations.
    gallery_candidates.sort(key=lambda x: x[0], reverse=True)
    tiles, tile_w, tile_h = [], 220, 250
    for _, image_path, row in gallery_candidates[:24]:
        img = cv2.imread(str(image_path))
        pts = np.rint(row["points"]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (0, 200, 255), 3, cv2.LINE_AA)
        scale = min((tile_w - 8) / img.shape[1], (tile_h - 48) / img.shape[0])
        thumb = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
        tile = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
        xoff = (tile_w - thumb.shape[1]) // 2
        tile[5:5 + thumb.shape[0], xoff:xoff + thumb.shape[1]] = thumb
        caption = f'{row["split"]} | {row["class"]} | {row["bbox_width_px"]:.0f}x{row["bbox_height_px"]:.0f}px'
        cv2.putText(tile, caption[:34], (5, tile_h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(tile, f'CUT: {row["cut_sides"]}', (5, tile_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 100, 220), 1, cv2.LINE_AA)
        tiles.append(tile)
    if tiles:
        cols = 4
        rows = math.ceil(len(tiles) / cols)
        sheet = np.full((rows * tile_h, cols * tile_w, 3), 235, dtype=np.uint8)
        for i, tile in enumerate(tiles):
            y, x = divmod(i, cols)
            sheet[y * tile_h:(y + 1) * tile_h, x * tile_w:(x + 1) * tile_w] = tile
        cv2.imwrite(str(output / "edge_cut_gallery.jpg"), sheet)

    print(f"Analyzed {total_images} images and {len(instance_rows)} labeled gate instances.")
    print(f"Edge-cut instances: {summary['edge_cut_instances']} ({summary['edge_cut_percent']}%).")
    print(f"Results saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
