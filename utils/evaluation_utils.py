"""
utils/evaluation_utils.py
─────────────────────────
Etiketli görüntü veri kümeleri için yardımcılar.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Tuple

from core.performance_profiler import AlgorithmStats

BBox = Tuple[int, int, int, int]


def load_ground_truth_map(path: str) -> Dict[str, List[BBox]]:
    """
    JSON dosyasından ground-truth bounding box sözlüğü yükler.

    Beklenen format:
    {
      "images": [
        {
          "file_name": "portrait_01.jpg",
          "faces": [{"bbox": [x, y, w, h]}]
        }
      ]
    }
    """
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    images = payload.get("images")
    if not isinstance(images, list):
        raise ValueError("Etiket dosyasında 'images' listesi bulunamadı.")

    gt_map: Dict[str, List[BBox]] = {}
    for item in images:
        if not isinstance(item, dict):
            continue
        file_name = item.get("file_name")
        faces = item.get("faces", [])
        if not file_name:
            continue

        boxes: List[BBox] = []
        for face in faces:
            if not isinstance(face, dict):
                continue
            bbox = face.get("bbox")
            if (
                isinstance(bbox, list)
                and len(bbox) == 4
                and all(isinstance(v, (int, float)) for v in bbox)
            ):
                x, y, w, h = bbox
                boxes.append((int(x), int(y), int(w), int(h)))

        gt_map[file_name] = boxes

    if not gt_map:
        raise ValueError("Etiket dosyasından geçerli bounding box okunamadı.")
    return gt_map


def has_ground_truth_metrics(stats: Dict[str, AlgorithmStats]) -> bool:
    """Precision / Recall / F1 bilgisi var mı?"""
    return any(s.precision is not None for s in stats.values())


def export_evaluation_json(stats: Dict[str, AlgorithmStats], path: str) -> str:
    """İstatistikleri JSON olarak dışa aktarır."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = {name: stat.to_dict() for name, stat in stats.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return os.path.abspath(path)


def export_evaluation_markdown(stats: Dict[str, AlgorithmStats], path: str) -> str:
    """Değerlendirme metriklerini okunabilir markdown tablo olarak yazar."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    lines = [
        "# Etiketli Dogruluk Sonuclari",
        "",
        "| Algoritma | Precision | Recall | F1-Score |",
        "| --- | ---: | ---: | ---: |",
    ]

    for name, stat in stats.items():
        p = "-" if stat.precision is None else f"{stat.precision:.4f}"
        r = "-" if stat.recall is None else f"{stat.recall:.4f}"
        f1 = "-" if stat.f1_score is None else f"{stat.f1_score:.4f}"
        lines.append(f"| {name} | {p} | {r} | {f1} |")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return os.path.abspath(path)


def first_supported_label(
    gt_map: Dict[str, List[BBox]],
    candidates: Iterable[str],
) -> Tuple[str, List[BBox]] | Tuple[None, None]:
    """
    Farklı aday anahtarlar içinden ilk eşleşen etiket listesini döner.
    """
    for name in candidates:
        if name in gt_map:
            return name, gt_map[name]
    return None, None
