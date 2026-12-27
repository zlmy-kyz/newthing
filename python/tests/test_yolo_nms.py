import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "yolo_nms"))
from decoder import DetectionBox, class_aware_nms, compute_iou, decode_yolov2_grid


def test_decode_yolov2_grid_exact_center_and_anchors() -> None:
    anchors = np.array([[0.12, 0.24], [0.20, 0.20]], dtype=np.float32)
    head = np.full((7, 7, 2, 8), -8.0, dtype=np.float32)
    # Place a confident detection at cell (cx=3, cy=2), anchor=1
    head[2, 3, 1, 0:4] = [0.0, 0.0, 0.0, 0.0]  # sigmoid=0.5, exp=1.0
    head[2, 3, 1, 4] = 4.0  # high objectness
    head[2, 3, 1, 5:8] = [0.1, 4.5, 0.2]  # class 1

    boxes = decode_yolov2_grid(head, anchors, conf_threshold=0.5)
    assert len(boxes) == 1
    b = boxes[0]
    assert b.class_id == 1
    assert np.isclose((b.x1 + b.x2) / 2.0, 3.5 / 7.0, atol=1e-5)
    assert np.isclose((b.y1 + b.y2) / 2.0, 2.5 / 7.0, atol=1e-5)
    assert np.isclose(b.x2 - b.x1, 0.20, atol=1e-5)


def test_class_aware_nms_suppresses_same_class_duplicates_only() -> None:
    b_top = DetectionBox(0.2, 0.2, 0.5, 0.5, score=0.95, class_id=0)
    b_dup = DetectionBox(0.22, 0.22, 0.52, 0.52, score=0.80, class_id=0)
    b_other_cls = DetectionBox(0.22, 0.22, 0.52, 0.52, score=0.75, class_id=1)

    assert compute_iou(b_top, b_dup) > 0.7
    kept = class_aware_nms([b_dup, b_other_cls, b_top], iou_threshold=0.45)
    assert kept == [b_top, b_other_cls]
