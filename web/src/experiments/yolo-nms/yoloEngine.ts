export type YoloClassId = 'car' | 'person' | 'chip' | 'drone';

export type YoloStage = 'grid' | 'confidence' | 'nms' | 'final';

export type YoloSceneId = 'street' | 'factory' | 'overlap';

export interface YoloClassSpec {
  id: YoloClassId;
  label: string;
  color: string;
  bgTint: string;
}

export const YOLO_CLASSES: YoloClassSpec[] = [
  { id: 'car', label: '车辆', color: '#34d399', bgTint: 'rgba(52, 211, 153, 0.16)' },
  { id: 'person', label: '行人', color: '#fbbf24', bgTint: 'rgba(251, 191, 36, 0.16)' },
  { id: 'chip', label: '芯片', color: '#38bdf8', bgTint: 'rgba(56, 189, 248, 0.16)' },
  { id: 'drone', label: '无人机', color: '#a78bfa', bgTint: 'rgba(167, 139, 250, 0.16)' },
];

export const YOLO_CLASS_MAP: Record<YoloClassId, YoloClassSpec> = Object.fromEntries(
  YOLO_CLASSES.map((c) => [c.id, c]),
) as Record<YoloClassId, YoloClassSpec>;

export interface AnchorPrior {
  id: number;
  name: string;
  /** Width & height normalized to [0, 1] image scale */
  w: number;
  h: number;
}

export const YOLO_ANCHORS: AnchorPrior[] = [
  { id: 0, name: '竖长 Anchor', w: 0.11, h: 0.24 },
  { id: 1, name: '方形 Anchor', w: 0.18, h: 0.18 },
  { id: 2, name: '扁宽 Anchor', w: 0.28, h: 0.15 },
];

export interface SceneObject {
  id: string;
  classId: YoloClassId;
  /** Normalized center x, y and width, height in [0, 1] */
  cx: number;
  cy: number;
  w: number;
  h: number;
}

export interface RectBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface YoloCandidate {
  id: string;
  cellX: number;
  cellY: number;
  anchorId: number;
  /** Raw YOLOv2 network predictions before activation */
  tx: number;
  ty: number;
  tw: number;
  th: number;
  to: number;
  /** Decoded normalized center & size */
  bx: number;
  by: number;
  bw: number;
  bh: number;
  rect: RectBox;
  objectness: number;
  classId: YoloClassId;
  classProb: number;
  score: number;
  passedConf: boolean;
  /** Populated during NMS */
  nmsStatus: 'filtered' | 'kept' | 'suppressed';
  suppressedById: string | null;
  suppressedIou: number | null;
  nmsStepIndex: number | null;
}

export interface NmsComparison {
  candidateId: string;
  iou: number;
  suppressed: boolean;
  intersectionRect: RectBox | null;
}

export interface NmsStep {
  stepIndex: number;
  keptId: string;
  keptClassId: YoloClassId;
  comparisons: NmsComparison[];
  suppressedIds: string[];
}

export interface YoloPipelineResult {
  gridSize: number;
  inputResolution: number;
  totalRawBoxes: number;
  tensorChannels: number;
  allCandidates: YoloCandidate[];
  confPassed: YoloCandidate[];
  nmsSteps: NmsStep[];
  finalDetections: YoloCandidate[];
  suppressedCount: number;
}

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function logit(p: number): number {
  const clamped = Math.max(1e-4, Math.min(1 - 1e-4, p));
  return Math.log(clamped / (1 - clamped));
}

export function centerToRect(bx: number, by: number, bw: number, bh: number): RectBox {
  return {
    x1: Math.max(0, bx - bw / 2),
    y1: Math.max(0, by - bh / 2),
    x2: Math.min(1, bx + bw / 2),
    y2: Math.min(1, by + bh / 2),
  };
}

export function computeIntersection(a: RectBox, b: RectBox): RectBox | null {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  if (x2 <= x1 || y2 <= y1) return null;
  return { x1, y1, x2, y2 };
}

export function computeIoU(a: RectBox, b: RectBox): number {
  const inter = computeIntersection(a, b);
  if (!inter) return 0;
  const interArea = (inter.x2 - inter.x1) * (inter.y2 - inter.y1);
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - interArea;
  return union > 1e-9 ? interArea / union : 0;
}

/** Decode a single YOLOv2 anchor prediction using exact paper equations. */
export function decodeYoloBox(
  cellX: number,
  cellY: number,
  gridSize: number,
  anchor: AnchorPrior,
  tx: number,
  ty: number,
  tw: number,
  th: number,
): { bx: number; by: number; bw: number; bh: number; rect: RectBox } {
  const bx = (sigmoid(tx) + cellX) / gridSize;
  const by = (sigmoid(ty) + cellY) / gridSize;
  const bw = Math.min(0.95, anchor.w * Math.exp(tw));
  const bh = Math.min(0.95, anchor.h * Math.exp(th));
  return { bx, by, bw, bh, rect: centerToRect(bx, by, bw, bh) };
}

export function getPresetSceneObjects(sceneId: YoloSceneId): SceneObject[] {
  if (sceneId === 'factory') {
    return [
      { id: 'obj-1', classId: 'chip', cx: 0.27, cy: 0.34, w: 0.19, h: 0.18 },
      { id: 'obj-2', classId: 'chip', cx: 0.68, cy: 0.36, w: 0.2, h: 0.18 },
      { id: 'obj-3', classId: 'drone', cx: 0.48, cy: 0.72, w: 0.27, h: 0.16 },
      { id: 'obj-4', classId: 'chip', cx: 0.24, cy: 0.74, w: 0.16, h: 0.16 },
    ];
  }

  if (sceneId === 'overlap') {
    return [
      { id: 'obj-1', classId: 'car', cx: 0.34, cy: 0.52, w: 0.28, h: 0.17 },
      { id: 'obj-2', classId: 'car', cx: 0.51, cy: 0.56, w: 0.27, h: 0.17 },
      { id: 'obj-3', classId: 'person', cx: 0.73, cy: 0.48, w: 0.11, h: 0.26 },
      { id: 'obj-4', classId: 'person', cx: 0.81, cy: 0.52, w: 0.11, h: 0.25 },
    ];
  }

  // street (default): clear cars + pedestrian + drone overhead
  return [
    { id: 'obj-1', classId: 'car', cx: 0.31, cy: 0.64, w: 0.29, h: 0.17 },
    { id: 'obj-2', classId: 'car', cx: 0.67, cy: 0.67, w: 0.26, h: 0.16 },
    { id: 'obj-3', classId: 'person', cx: 0.48, cy: 0.58, w: 0.11, h: 0.27 },
    { id: 'obj-4', classId: 'drone', cx: 0.62, cy: 0.24, w: 0.22, h: 0.13 },
  ];
}

function deterministicHash(seed: number): number {
  let x = (seed ^ 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  return ((x ^ (x >>> 16)) >>> 0) / 0xffffffff;
}

/**
 * Simulate a realistic YOLOv2 head output tensor for an S x S grid and run full
 * Confidence Filtering + step-by-step Class-Aware NMS.
 */
export function runYoloPipeline(
  objects: SceneObject[],
  gridSize: number,
  confThreshold: number,
  iouThreshold: number,
): YoloPipelineResult {
  const inputResolution = gridSize * 32;
  const allCandidates: YoloCandidate[] = [];

  for (let cy = 0; cy < gridSize; cy++) {
    for (let cx = 0; cx < gridSize; cx++) {
      for (const anchor of YOLO_ANCHORS) {
        const seedBase = cy * 131 + cx * 37 + anchor.id * 17 + gridSize * 7;
        const h1 = deterministicHash(seedBase) - 0.5;
        const h2 = deterministicHash(seedBase + 101) - 0.5;
        const h3 = deterministicHash(seedBase + 211) - 0.5;
        const h4 = deterministicHash(seedBase + 307) - 0.5;

        // Find the strongest ground-truth object influencing this (cell, anchor)
        let bestObj: SceneObject | null = null;
        let bestInfluence = 0;

        for (const obj of objects) {
          const objCellX = Math.min(gridSize - 1, Math.max(0, Math.floor(obj.cx * gridSize)));
          const objCellY = Math.min(gridSize - 1, Math.max(0, Math.floor(obj.cy * gridSize)));
          const cellDist = Math.hypot(cx - objCellX, cy - objCellY);
          if (cellDist > 1.45) continue;

          // Anchor shape compatibility (IoU of centered anchor vs centered object)
          const anchorMatch = computeIoU(
            centerToRect(0.5, 0.5, anchor.w, anchor.h),
            centerToRect(0.5, 0.5, obj.w, obj.h),
          );

          // Center cell gets peak objectness; immediate neighbors get decaying redundant detections
          const spatialDecay =
            cellDist === 0 ? 1.0 : cellDist <= 1.01 ? 0.78 : 0.54;
          const anchorBoost = 0.58 + 0.42 * anchorMatch;
          const influence = spatialDecay * anchorBoost;

          if (influence > bestInfluence) {
            bestInfluence = influence;
            bestObj = obj;
          }
        }

        let tx: number;
        let ty: number;
        let tw: number;
        let th: number;
        let objectness: number;
        let classId: YoloClassId;
        let classProb: number;
        let decoded: { bx: number; by: number; bw: number; bh: number; rect: RectBox };

        if (bestObj && bestInfluence > 0.25) {
          const isCenterCell =
            cx === Math.min(gridSize - 1, Math.max(0, Math.floor(bestObj.cx * gridSize))) &&
            cy === Math.min(gridSize - 1, Math.max(0, Math.floor(bestObj.cy * gridSize)));

          // Compute YOLOv2 offsets pulling the cell's box toward the object with slight realistic jitter
          const jitterPos = isCenterCell ? 0.05 : 0.09;
          const targetOffsetX = Math.max(
            0.03,
            Math.min(0.97, bestObj.cx * gridSize - cx + h1 * jitterPos),
          );
          const targetOffsetY = Math.max(
            0.03,
            Math.min(0.97, bestObj.cy * gridSize - cy + h2 * jitterPos),
          );
          tx = logit(targetOffsetX);
          ty = logit(targetOffsetY);

          const jitterScaleW = 1 + h3 * (isCenterCell ? 0.07 : 0.14);
          const jitterScaleH = 1 + h4 * (isCenterCell ? 0.07 : 0.14);
          tw = Math.log(Math.max(0.35, (bestObj.w * jitterScaleW) / anchor.w));
          th = Math.log(Math.max(0.35, (bestObj.h * jitterScaleH) / anchor.h));

          decoded = decodeYoloBox(cx, cy, gridSize, anchor, tx, ty, tw, th);

          // In real YOLOv2, predicted objectness approximates IoU(pred_box, ground_truth)
          const gtRect = centerToRect(bestObj.cx, bestObj.cy, bestObj.w, bestObj.h);
          const gtIoU = computeIoU(decoded.rect, gtRect);
          const anchorMatch = computeIoU(
            centerToRect(0.5, 0.5, anchor.w, anchor.h),
            centerToRect(0.5, 0.5, bestObj.w, bestObj.h),
          );
          const centerBonus = isCenterCell ? 0.08 : -0.05;
          // Only boxes with meaningful overlap against GT produce high objectness
          const rawObj =
            gtIoU >= 0.52
              ? gtIoU * (0.86 + 0.14 * anchorMatch) + centerBonus + h1 * 0.03
              : gtIoU * 0.52;
          objectness = Math.min(0.98, Math.max(0.05, rawObj));
          classId = bestObj.classId;
          classProb = Math.min(
            0.99,
            Math.max(0.76, 0.87 + gtIoU * 0.12 + h2 * 0.03),
          );
        } else {
          // Background grid cell: low confidence noise proposal
          tx = h1 * 1.4;
          ty = h2 * 1.4;
          tw = h3 * 0.45;
          th = h4 * 0.45;
          decoded = decodeYoloBox(cx, cy, gridSize, anchor, tx, ty, tw, th);
          objectness = 0.03 + deterministicHash(seedBase + 409) * 0.16;
          classId = YOLO_CLASSES[seedBase % YOLO_CLASSES.length].id;
          classProb = 0.42 + deterministicHash(seedBase + 521) * 0.36;
        }

        const score = objectness * classProb;
        const passedConf = score >= confThreshold;

        allCandidates.push({
          id: `c${cx}_${cy}_a${anchor.id}`,
          cellX: cx,
          cellY: cy,
          anchorId: anchor.id,
          tx,
          ty,
          tw,
          th,
          to: logit(objectness),
          bx: decoded.bx,
          by: decoded.by,
          bw: decoded.bw,
          bh: decoded.bh,
          rect: decoded.rect,
          objectness,
          classId,
          classProb,
          score,
          passedConf,
          nmsStatus: passedConf ? 'kept' : 'filtered',
          suppressedById: null,
          suppressedIou: null,
          nmsStepIndex: null,
        });
      }
    }
  }

  // Stage 2: Filter & sort descending by score
  const confPassed = allCandidates
    .filter((c) => c.passedConf)
    .sort((a, b) => b.score - a.score);

  // Stage 3: Step-by-step Class-Aware Non-Maximum Suppression
  const suppressedSet = new Set<string>();
  const keptSet = new Set<string>();
  const nmsSteps: NmsStep[] = [];
  const finalDetections: YoloCandidate[] = [];

  for (let i = 0; i < confPassed.length; i++) {
    const current = confPassed[i];
    if (suppressedSet.has(current.id)) continue;

    const stepIndex = nmsSteps.length;
    keptSet.add(current.id);
    current.nmsStatus = 'kept';
    current.nmsStepIndex = stepIndex;
    finalDetections.push(current);

    const comparisons: NmsComparison[] = [];
    const suppressedIds: string[] = [];

    for (let j = i + 1; j < confPassed.length; j++) {
      const other = confPassed[j];
      if (suppressedSet.has(other.id) || other.classId !== current.classId) {
        continue;
      }

      const iou = computeIoU(current.rect, other.rect);
      if (iou > 0.01) {
        const inter = computeIntersection(current.rect, other.rect);
        const suppressed = iou >= iouThreshold;
        comparisons.push({
          candidateId: other.id,
          iou,
          suppressed,
          intersectionRect: inter,
        });
        if (suppressed) {
          suppressedSet.add(other.id);
          suppressedIds.push(other.id);
          other.nmsStatus = 'suppressed';
          other.suppressedById = current.id;
          other.suppressedIou = iou;
          other.nmsStepIndex = stepIndex;
        }
      }
    }

    nmsSteps.push({
      stepIndex,
      keptId: current.id,
      keptClassId: current.classId,
      comparisons,
      suppressedIds,
    });
  }

  // Output tensor channels per cell: A * (4 coords + 1 objectness + C classes)
  const tensorChannels = YOLO_ANCHORS.length * (5 + YOLO_CLASSES.length);

  return {
    gridSize,
    inputResolution,
    totalRawBoxes: gridSize * gridSize * YOLO_ANCHORS.length,
    tensorChannels,
    allCandidates,
    confPassed,
    nmsSteps,
    finalDetections,
    suppressedCount: suppressedSet.size,
  };
}
