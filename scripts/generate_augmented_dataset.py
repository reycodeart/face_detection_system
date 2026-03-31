"""
scripts/generate_augmented_dataset.py
─────────────────────────────────────
Mevcut temel portrelerden etiketleri korunmuş artırılmış veri kümesi üretir.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


def _ensure_dir(path: str | Path) -> None:
    os.makedirs(os.path.abspath(path), exist_ok=True)


def _clip_box(box: BBox, width: int, height: int) -> BBox | None:
    x, y, w, h = box
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    nw = x2 - x1
    nh = y2 - y1
    if nw <= 1 or nh <= 1:
        return None
    return (int(x1), int(y1), int(nw), int(nh))


def _transform_points(
    pts: np.ndarray,
    matrix: np.ndarray,
) -> np.ndarray:
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    hom = np.hstack([pts.astype(np.float32), ones])
    return hom @ matrix.T


def _transform_box(box: BBox, matrix: np.ndarray, width: int, height: int) -> BBox | None:
    x, y, w, h = box
    corners = np.array(
        [
            [x, y],
            [x + w, y],
            [x, y + h],
            [x + w, y + h],
        ],
        dtype=np.float32,
    )
    out = _transform_points(corners, matrix)
    x1 = float(np.min(out[:, 0]))
    y1 = float(np.min(out[:, 1]))
    x2 = float(np.max(out[:, 0]))
    y2 = float(np.max(out[:, 1]))
    return _clip_box((round(x1), round(y1), round(x2 - x1), round(y2 - y1)), width, height)


def _apply_affine(
    image: np.ndarray,
    boxes: Iterable[BBox],
    matrix: np.ndarray,
) -> tuple[np.ndarray, List[BBox]]:
    height, width = image.shape[:2]
    transformed = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    new_boxes: List[BBox] = []
    for box in boxes:
        out_box = _transform_box(box, matrix, width, height)
        if out_box is not None:
            new_boxes.append(out_box)
    return transformed, new_boxes


def _adjust_brightness_contrast(image: np.ndarray, alpha: float, beta: int) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def _resize_and_pad(
    image: np.ndarray,
    boxes: Iterable[BBox],
    scale: float,
) -> tuple[np.ndarray, List[BBox]]:
    height, width = image.shape[:2]
    resized = cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_LINEAR,
    )
    out = np.zeros_like(image)
    rh, rw = resized.shape[:2]
    y_off = max(0, (height - rh) // 2)
    x_off = max(0, (width - rw) // 2)

    y2 = min(height, y_off + rh)
    x2 = min(width, x_off + rw)
    cropped = resized[: y2 - y_off, : x2 - x_off]
    out[y_off:y2, x_off:x2] = cropped

    new_boxes: List[BBox] = []
    for x, y, w, h in boxes:
        nx = int(round(x * scale)) + x_off
        ny = int(round(y * scale)) + y_off
        nw = int(round(w * scale))
        nh = int(round(h * scale))
        clipped = _clip_box((nx, ny, nw, nh), width, height)
        if clipped is not None:
            new_boxes.append(clipped)
    return out, new_boxes


def _variant_specs() -> list[dict]:
    return [
        {"name": "orig", "angle": 0.0, "alpha": 1.0, "beta": 0, "scale": 1.0, "blur": 0},
        {"name": "bright", "angle": 0.0, "alpha": 1.08, "beta": 18, "scale": 1.0, "blur": 0},
        {"name": "dark", "angle": 0.0, "alpha": 0.88, "beta": -18, "scale": 1.0, "blur": 0},
        {"name": "high_contrast", "angle": 0.0, "alpha": 1.18, "beta": 0, "scale": 1.0, "blur": 0},
        {"name": "soft", "angle": 0.0, "alpha": 1.0, "beta": 0, "scale": 1.0, "blur": 3},
        {"name": "rot_m6", "angle": -6.0, "alpha": 1.0, "beta": 0, "scale": 1.0, "blur": 0},
        {"name": "rot_p6", "angle": 6.0, "alpha": 1.0, "beta": 0, "scale": 1.0, "blur": 0},
        {"name": "rot_m10", "angle": -10.0, "alpha": 1.0, "beta": 0, "scale": 1.0, "blur": 0},
        {"name": "rot_p10", "angle": 10.0, "alpha": 1.0, "beta": 0, "scale": 1.0, "blur": 0},
        {"name": "zoom_in", "angle": 0.0, "alpha": 1.0, "beta": 0, "scale": 1.08, "blur": 0},
        {"name": "zoom_out", "angle": 0.0, "alpha": 1.0, "beta": 0, "scale": 0.92, "blur": 0},
        {"name": "dark_soft", "angle": 0.0, "alpha": 0.9, "beta": -12, "scale": 1.0, "blur": 5},
        {"name": "bright_rot", "angle": 4.0, "alpha": 1.05, "beta": 10, "scale": 1.0, "blur": 0},
        {"name": "contrast_rot", "angle": -4.0, "alpha": 1.15, "beta": 0, "scale": 1.0, "blur": 0},
        {"name": "zoom_dark", "angle": 0.0, "alpha": 0.92, "beta": -10, "scale": 1.05, "blur": 0},
        {"name": "zoom_bright", "angle": 0.0, "alpha": 1.05, "beta": 14, "scale": 0.95, "blur": 0},
        {"name": "rot_soft", "angle": 8.0, "alpha": 1.0, "beta": 0, "scale": 1.0, "blur": 3},
    ]


def generate_dataset(
    annotations_path: str,
    input_dir: str,
    output_dir: str,
) -> None:
    with open(annotations_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    images = payload.get("images", [])
    out_img_dir = os.path.join(output_dir, "images")
    out_lbl_dir = os.path.join(output_dir, "labels")
    _ensure_dir(out_img_dir)
    _ensure_dir(out_lbl_dir)

    generated: list[dict] = []
    specs = _variant_specs()

    for item in images:
        file_name = item["file_name"]
        src_path = os.path.join(input_dir, file_name)
        image = cv2.imread(src_path)
        if image is None:
            raise RuntimeError(f"Goruntu okunamadi: {src_path}")

        boxes = [tuple(face["bbox"]) for face in item.get("faces", [])]
        height, width = image.shape[:2]
        cx, cy = width / 2.0, height / 2.0
        stem = Path(file_name).stem

        for spec in specs:
            work = image.copy()
            work_boxes = list(boxes)

            if abs(spec["scale"] - 1.0) > 1e-6:
                work, work_boxes = _resize_and_pad(work, work_boxes, spec["scale"])

            if abs(spec["angle"]) > 1e-6:
                matrix = cv2.getRotationMatrix2D((cx, cy), spec["angle"], 1.0)
                work, work_boxes = _apply_affine(work, work_boxes, matrix)

            if spec["alpha"] != 1.0 or spec["beta"] != 0:
                work = _adjust_brightness_contrast(work, spec["alpha"], spec["beta"])

            if spec["blur"] > 0:
                k = int(spec["blur"])
                if k % 2 == 0:
                    k += 1
                work = cv2.GaussianBlur(work, (k, k), 0)

            out_name = f"{stem}_{spec['name']}.jpg"
            out_path = os.path.join(out_img_dir, out_name)
            cv2.imwrite(out_path, work)
            generated.append(
                {
                    "file_name": out_name,
                    "width": width,
                    "height": height,
                    "faces": [{"bbox": [int(x), int(y), int(w), int(h)], "label": "face"} for x, y, w, h in work_boxes],
                    "source": item.get("source"),
                    "derived_from": file_name,
                    "augmentation": spec["name"],
                }
            )

    with open(os.path.join(out_lbl_dir, "annotations.json"), "w", encoding="utf-8") as f:
        json.dump({"images": generated}, f, indent=2, ensure_ascii=False)

    print(f"Generated {len(generated)} images into {output_dir}")


if __name__ == "__main__":
    base_dir = "/workspace/dataset/sample_faces"
    generate_dataset(
        annotations_path=os.path.join(base_dir, "labels", "annotations.json"),
        input_dir=os.path.join(base_dir, "images"),
        output_dir="/workspace/dataset/sample_faces_augmented",
    )
