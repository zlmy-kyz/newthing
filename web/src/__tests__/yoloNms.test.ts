import { describe, expect, it } from 'vitest';
import {
  YOLO_ANCHORS,
  centerToRect,
  computeIoU,
  decodeYoloBox,
  getPresetSceneObjects,
  runYoloPipeline,
} from '../experiments/yolo-nms/yoloEngine';

describe('YOLOv2 Grid Decoding + NMS Engine', () => {
  it('computes exact IoU for identical, disjoint, and half-overlapping boxes', () => {
    const a = centerToRect(0.5, 0.5, 0.2, 0.2);
    const same = centerToRect(0.5, 0.5, 0.2, 0.2);
    const disjoint = centerToRect(0.85, 0.85, 0.1, 0.1);
    const halfShift = centerToRect(0.6, 0.5, 0.2, 0.2);

    expect(computeIoU(a, same)).toBeCloseTo(1, 6);
    expect(computeIoU(a, disjoint)).toBe(0);
    // Intersection = 0.1 * 0.2 = 0.02, Union = 0.04 + 0.04 - 0.02 = 0.06 -> IoU = 1/3
    expect(computeIoU(a, halfShift)).toBeCloseTo(1 / 3, 5);
  });

  it('decodes YOLOv2 anchor boxes via sigmoid(tx)+cx and pw*exp(tw)', () => {
    // tx=0, ty=0 => sigmoid=0.5 => exact center of cell (3, 4) in 10x10 grid => (0.35, 0.45)
    // tw=0, th=0 => exact anchor size
    const decoded = decodeYoloBox(3, 4, 10, YOLO_ANCHORS[1], 0, 0, 0, 0);
    expect(decoded.bx).toBeCloseTo(0.35, 6);
    expect(decoded.by).toBeCloseTo(0.45, 6);
    expect(decoded.bw).toBeCloseTo(YOLO_ANCHORS[1].w, 6);
    expect(decoded.bh).toBeCloseTo(YOLO_ANCHORS[1].h, 6);
  });

  it('runs end-to-end Grid -> Confidence -> NMS suppressing duplicate detections', () => {
    const objects = getPresetSceneObjects('street');
    const result = runYoloPipeline(objects, 10, 0.35, 0.45);

    expect(result.inputResolution).toBe(320);
    expect(result.totalRawBoxes).toBe(300);
    expect(result.confPassed.length).toBeGreaterThan(objects.length);
    expect(result.suppressedCount).toBeGreaterThan(0);
    expect(result.finalDetections.length).toBe(objects.length);

    // No two kept boxes of the same class may exceed the IoU threshold
    for (let i = 0; i < result.finalDetections.length; i++) {
      for (let j = i + 1; j < result.finalDetections.length; j++) {
        const a = result.finalDetections[i];
        const b = result.finalDetections[j];
        if (a.classId === b.classId) {
          expect(computeIoU(a.rect, b.rect)).toBeLessThan(0.45);
        }
      }
    }
  });

  it('keeps fewer overlapping boxes when IoU threshold is lowered on overlap scene', () => {
    const objects = getPresetSceneObjects('overlap');
    const strictNms = runYoloPipeline(objects, 7, 0.35, 0.15);
    const looseNms = runYoloPipeline(objects, 7, 0.35, 0.75);

    expect(strictNms.finalDetections.length).toBeLessThanOrEqual(
      looseNms.finalDetections.length,
    );
  });
});
