"""Reference NumPy implementation of YOLOv2 grid box decoding and Class-Aware NMS."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectionBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    cell_x: int = 0
    cell_y: int = 0
    anchor_id: int = 0


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def compute_iou(a: DetectionBox, b: DetectionBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def decode_yolov2_grid(
    raw_head: np.ndarray,
    anchors: np.ndarray,
    conf_threshold: float = 0.35,
) -> list[DetectionBox]:
    """Decode raw YOLOv2 head tensor of shape [S, S, A, 5 + C] into normalized candidate boxes."""
    grid_h, grid_w, num_anchors, channels = raw_head.shape
    num_classes = channels - 5
    if num_classes <= 0 or anchors.shape != (num_anchors, 2):
        raise ValueError("Invalid head tensor or anchors shape")

    candidates: list[DetectionBox] = []
    for cy in range(grid_h):
        for cx in range(grid_w):
            for a in range(num_anchors):
                cell = raw_head[cy, cx, a]
                bx = (float(sigmoid(cell[0])) + cx) / grid_w
                by = (float(sigmoid(cell[1])) + cy) / grid_h
                bw = float(anchors[a, 0] * np.exp(cell[2]))
                bh = float(anchors[a, 1] * np.exp(cell[3]))
                obj = float(sigmoid(cell[4]))

                logits = cell[5:]
                exps = np.exp(logits - np.max(logits))
                probs = exps / np.sum(exps)
                cls_id = int(np.argmax(probs))
                score = obj * float(probs[cls_id])

                if score >= conf_threshold:
                    candidates.append(
                        DetectionBox(
                            x1=max(0.0, bx - bw / 2.0),
                            y1=max(0.0, by - bh / 2.0),
                            x2=min(1.0, bx + bw / 2.0),
                            y2=min(1.0, by + bh / 2.0),
                            score=score,
                            class_id=cls_id,
                            cell_x=cx,
                            cell_y=cy,
                            anchor_id=a,
                        )
                    )
    return candidates


def class_aware_nms(
    boxes: list[DetectionBox],
    iou_threshold: float = 0.45,
) -> list[DetectionBox]:
    """Run greedy class-aware Non-Maximum Suppression matching YOLOv2 CPU post-processing."""
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[DetectionBox] = []
    suppressed = [False] * len(ordered)

    for i, cur in enumerate(ordered):
        if suppressed[i]:
            continue
        kept.append(cur)
        for j in range(i + 1, len(ordered)):
            if suppressed[j] or ordered[j].class_id != cur.class_id:
                continue
            if compute_iou(cur, ordered[j]) >= iou_threshold:
                suppressed[j] = True

    return kept
