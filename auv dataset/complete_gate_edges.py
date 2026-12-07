"""Estimate likely full gate outlines from learned shape ratios in the train set.

This is a shape-prior estimate, not a recovery of unseen pixels. Predictions are
drawn dashed on a padded canvas and include a broad dataset-derived range.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


COLORS = {0: (35, 220, 35), 1: (40, 60, 245)}
ESTIMATE_COLOR = (255, 220, 20)


def read_polygons(label_path, width, height):
    polygons = {}
    if not label_path.exists():
        return polygons
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if len(fields) < 7 or (len(fields) - 1) % 2:
            continue
        try:
            cls = int(float(fields[0]))
            pts = np.asarray([float(v) for v in fields[1:]], np.float32).reshape(-1, 2)
        except (ValueError, OverflowError):
            continue
        pts[:, 0] *= width - 1
        pts[:, 1] *= height - 1
        polygons[line_no] = (cls, pts)
    return polygons


def dashed_polyline(image, points, color, thickness=2, dash=8, gap=5):
    p = np.asarray(points, np.float32).reshape(-1, 2)
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        vec = b - a
        length = float(np.linalg.norm(vec))
        if length < 1:
            continue
        unit = vec / length
        pos = 0.0
        while pos < length:
            end = min(pos + dash, length)
            p0 = np.rint(a + unit * pos).astype(int)
            p1 = np.rint(a + unit * end).astype(int)
            cv2.line(image, tuple(p0), tuple(p1), color, thickness, cv2.LINE_AA)
            pos += dash + gap


def estimate_full_rect(row, ratio_med, ratio_low, ratio_high):
    major = float(row["length_px_major_axis"])
    minor = float(row["breadth_px_minor_axis"])
    if major <= 1 or minor <= 1:
        return None
    visible_ratio = major / minor
    if visible_ratio <= ratio_med:
        full_major = max(major, minor * ratio_med)
        full_minor = minor
        low_major = max(major, minor * ratio_low)
        high_major = max(major, minor * ratio_high)
        low_minor = high_minor = minor
        changed_axis = "major"
    else:
        full_major = major
        full_minor = max(minor, major / ratio_med)
        low_major = high_major = major
        low_minor = max(minor, major / ratio_high)
        high_minor = max(minor, major / ratio_low)
        changed_axis = "minor"

    theta = math.radians(float(row["major_axis_angle_deg"]))
    u = np.array([math.cos(theta), math.sin(theta)], np.float32)
    v = np.array([-math.sin(theta), math.cos(theta)], np.float32)
    sides = set(filter(None, row["cut_sides"].split(",")))
    cx, cy = float(row["rot_center_x_px"]), float(row["rot_center_y_px"])
    w, h = int(row["image_width_px"]), int(row["image_height_px"])
    xrad = abs(float(u[0])) * full_major / 2 + abs(float(v[0])) * full_minor / 2
    yrad = abs(float(u[1])) * full_major / 2 + abs(float(v[1])) * full_minor / 2
    if "left" in sides and "right" in sides:
        cx = (w - 1) / 2
    elif "left" in sides:
        cx = xrad
    elif "right" in sides:
        cx = w - 1 - xrad
    if "top" in sides and "bottom" in sides:
        cy = (h - 1) / 2
    elif "top" in sides:
        cy = yrad
    elif "bottom" in sides:
        cy = h - 1 - yrad

    corners = []
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corners.append(np.array([cx, cy], np.float32) + a * u * full_major / 2 + b * v * full_minor / 2)
    return {
        "corners": np.asarray(corners, np.float32),
        "estimated_full_major_px": round(full_major, 1),
        "estimated_full_minor_px": round(full_minor, 1),
        "estimated_major_low_px": round(low_major, 1),
        "estimated_major_high_px": round(high_major, 1),
        "estimated_minor_low_px": round(low_minor, 1),
        "estimated_minor_high_px": round(high_minor, 1),
        "shape_prior_ratio": round(ratio_med, 3),
        "shape_prior_ratio_q10_q90": [round(ratio_low, 3), round(ratio_high, 3)],
        "estimated_axis_extended": changed_axis,
        "confidence": "low" if (ratio_high - ratio_low) / max(ratio_med, 1e-6) > 0.8 else "medium",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="dataset_clean")
    ap.add_argument("--analysis", default="dataset_shape_analysis")
    args = ap.parse_args()
    dataset, analysis = Path(args.dataset), Path(args.analysis)
    with (analysis / "instance_measurements.csv").open(newline="", encoding="utf-8-sig") as f:
        measurements = list(csv.DictReader(f))

    priors = {}
    for cls_name in ("green gate", "red gate"):
        ratios = [float(r["length_px_major_axis"]) / max(1.0, float(r["breadth_px_minor_axis"]))
                  for r in measurements
                  if r["split"] == "train" and r["class"] == cls_name and r["edge_cut"] == "False"
                  and float(r["breadth_px_minor_axis"]) > 1]
        q10, med, q90 = np.quantile(ratios, [0.10, 0.50, 0.90]).tolist()
        priors[cls_name] = {"complete_train_instances": len(ratios), "major_minor_ratio_q10": round(q10, 3),
                            "major_minor_ratio_median": round(med, 3), "major_minor_ratio_q90": round(q90, 3)}

    by_image = defaultdict(list)
    estimate_rows = []
    for row in measurements:
        if row["edge_cut"] != "True":
            continue
        prior = priors[row["class"]]
        result = estimate_full_rect(row, prior["major_minor_ratio_median"], prior["major_minor_ratio_q10"], prior["major_minor_ratio_q90"])
        if result is None:
            continue
        result.update({k: row[k] for k in ("split", "image", "instance_id", "class", "cut_sides",
                                          "bbox_width_px", "bbox_height_px", "length_px_major_axis", "breadth_px_minor_axis")})
        by_image[(row["split"], row["image"])].append((row, result))
        estimate_rows.append(result)

    out_fields = ["split", "image", "instance_id", "class", "cut_sides", "bbox_width_px", "bbox_height_px",
                  "length_px_major_axis", "breadth_px_minor_axis", "estimated_full_major_px", "estimated_full_minor_px",
                  "estimated_major_low_px", "estimated_major_high_px", "estimated_minor_low_px", "estimated_minor_high_px",
                  "estimated_axis_extended", "shape_prior_ratio", "shape_prior_ratio_q10_q90", "confidence"]
    with (analysis / "completion_estimates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(estimate_rows)
    (analysis / "completion_shape_priors.json").write_text(json.dumps(priors, indent=2), encoding="utf-8")

    preview_root = analysis / "completion_previews"
    for (split, image_name), items in by_image.items():
        img_path = dataset / split / "images" / image_name
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        polygons = read_polygons(dataset / split / "labels" / f"{Path(image_name).stem}.txt", w, h)
        quads = [item[1]["corners"] for item in items]
        all_pts = np.vstack(quads)
        margin = 30
        left = max(0, int(math.ceil(-float(all_pts[:, 0].min()))) + margin)
        top = max(0, int(math.ceil(-float(all_pts[:, 1].min()))) + margin)
        right = max(0, int(math.ceil(float(all_pts[:, 0].max()) - (w - 1))) + margin)
        bottom = max(0, int(math.ceil(float(all_pts[:, 1].max()) - (h - 1))) + margin)
        legend_h = 24 * len(items) + 12
        canvas = np.full((h + top + bottom + legend_h, w + left + right, 3), 30, dtype=np.uint8)
        canvas[top:top + h, left:left + w] = image
        # Solid white rectangle is the original camera frame; dashed cyan is the estimated full outline.
        cv2.rectangle(canvas, (left, top), (left + w - 1, top + h - 1), (230, 230, 230), 2)
        legend = []
        for index, (source_row, result) in enumerate(items, 1):
            cls = int(source_row["class_id"])
            pts = polygons.get(int(source_row["label_line"]), (cls, np.zeros((0, 2), np.float32)))[1]
            if len(pts) >= 3:
                visible = np.rint(pts + np.array([left, top], np.float32)).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [visible], True, COLORS[cls], 2, cv2.LINE_AA)
            full = result["corners"] + np.array([left, top], np.float32)
            dashed_polyline(canvas, full, ESTIMATE_COLOR, 2)
            center = np.rint(full.mean(axis=0)).astype(int)
            cv2.putText(canvas, f"#{index}", tuple(center), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ESTIMATE_COLOR, 2, cv2.LINE_AA)
            legend.append(
                f'#{index} {result["class"]} cut:{result["cut_sides"]} | '
                f'est major {result["estimated_full_major_px"]:.0f}px '
                f'[{result["estimated_major_low_px"]:.0f}-{result["estimated_major_high_px"]:.0f}] '
                f'minor {result["estimated_full_minor_px"]:.0f}px '
                f'[{result["estimated_minor_low_px"]:.0f}-{result["estimated_minor_high_px"]:.0f}] LOW confidence'
            )
        legend_y = h + top + bottom + 20
        for i, text in enumerate(legend):
            yy = legend_y + i * 24
            cv2.putText(canvas, text[:130], (7, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, text[:130], (7, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
        dest = preview_root / split / image_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), canvas)

    print(f"Built {len(estimate_rows)} shape-prior estimates from {len(by_image)} edge-cut images.")
    print("Estimates are pixel-space predictions from complete training labels; review the low-confidence ranges before use.")
    print(f"Output: {analysis.resolve()}")


if __name__ == "__main__":
    main()
