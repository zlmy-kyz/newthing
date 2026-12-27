import { useRef, useState } from 'react';
import {
  YOLO_ANCHORS,
  YOLO_CLASS_MAP,
  type SceneObject,
  type YoloCandidate,
  type YoloPipelineResult,
  type YoloSceneId,
  type YoloStage,
} from './yoloEngine';

interface YoloSceneStageProps {
  sceneId: YoloSceneId;
  objects: SceneObject[];
  pipeline: YoloPipelineResult;
  stage: YoloStage;
  nmsStepIndex: number;
  selectedCell: { x: number; y: number };
  hoveredCandidateId: string | null;
  showGrid: boolean;
  onSelectCell: (x: number, y: number) => void;
  onMoveObject: (id: string, cx: number, cy: number) => void;
  onHoverCandidate: (id: string | null) => void;
}

const VB_W = 800;
const VB_H = 500;

function ObjectIllustration({ obj, isDragging }: { obj: SceneObject; isDragging: boolean }) {
  const x = (obj.cx - obj.w / 2) * VB_W;
  const y = (obj.cy - obj.h / 2) * VB_H;
  const w = obj.w * VB_W;
  const h = obj.h * VB_H;
  const spec = YOLO_CLASS_MAP[obj.classId];

  return (
    <g
      className={isDragging ? 'cursor-grabbing' : 'cursor-grab'}
      style={{ opacity: isDragging ? 0.96 : 0.92 }}
    >
      {/* Subtle hit surface */}
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={8}
        fill={spec.bgTint}
        stroke={isDragging ? spec.color : 'rgba(255,255,255,0.08)'}
        strokeWidth={isDragging ? 1.5 : 1}
        strokeDasharray={isDragging ? '4 3' : undefined}
      />

      {obj.classId === 'car' && (
        <g transform={`translate(${x}, ${y})`}>
          {/* Car body silhouette */}
          <path
            d={`M ${w * 0.08} ${h * 0.72} L ${w * 0.12} ${h * 0.44} L ${w * 0.28} ${h * 0.18} L ${w * 0.68} ${h * 0.18} L ${w * 0.86} ${h * 0.44} L ${w * 0.93} ${h * 0.56} L ${w * 0.93} ${h * 0.75} L ${w * 0.08} ${h * 0.75} Z`}
            fill="#1f2c3d"
            stroke="#34d399"
            strokeWidth="1.6"
          />
          {/* Windows */}
          <path
            d={`M ${w * 0.31} ${h * 0.24} L ${w * 0.64} ${h * 0.24} L ${w * 0.76} ${h * 0.44} L ${w * 0.22} ${h * 0.44} Z`}
            fill="#0f1722"
            stroke="#4ade80"
            strokeOpacity="0.45"
            strokeWidth="1"
          />
          {/* Wheels */}
          <circle cx={w * 0.27} cy={h * 0.77} r={h * 0.14} fill="#0b0f16" stroke="#94a3b8" strokeWidth="2.2" />
          <circle cx={w * 0.74} cy={h * 0.77} r={h * 0.14} fill="#0b0f16" stroke="#94a3b8" strokeWidth="2.2" />
          {/* Headlight glow */}
          <rect x={w * 0.87} y={h * 0.52} width={w * 0.06} height={h * 0.1} rx={2} fill="#fef08a" />
        </g>
      )}

      {obj.classId === 'person' && (
        <g transform={`translate(${x}, ${y})`}>
          {/* Head */}
          <circle cx={w * 0.5} cy={h * 0.18} r={Math.min(w * 0.22, h * 0.1)} fill="#fde68a" stroke="#fbbf24" strokeWidth="1.4" />
          {/* Torso */}
          <path
            d={`M ${w * 0.28} ${h * 0.32} Q ${w * 0.5} ${h * 0.27} ${w * 0.72} ${h * 0.32} L ${w * 0.68} ${h * 0.64} L ${w * 0.32} ${h * 0.64} Z`}
            fill="#2b2619"
            stroke="#fbbf24"
            strokeWidth="1.6"
          />
          {/* Legs */}
          <line x1={w * 0.42} y1={h * 0.64} x2={w * 0.35} y2={h * 0.92} stroke="#fbbf24" strokeWidth="3.2" strokeLinecap="round" />
          <line x1={w * 0.58} y1={h * 0.64} x2={w * 0.66} y2={h * 0.92} stroke="#fbbf24" strokeWidth="3.2" strokeLinecap="round" />
        </g>
      )}

      {obj.classId === 'chip' && (
        <g transform={`translate(${x}, ${y})`}>
          {/* Pins */}
          {[0.24, 0.41, 0.58, 0.75].map((p, idx) => (
            <g key={idx}>
              <line x1={w * p} y1={h * 0.07} x2={w * p} y2={h * 0.93} stroke="#38bdf8" strokeWidth="2.2" strokeOpacity="0.65" />
              <line x1={w * 0.07} y1={h * p} x2={w * 0.93} y2={h * p} stroke="#38bdf8" strokeWidth="2.2" strokeOpacity="0.65" />
            </g>
          ))}
          {/* Silicon package */}
          <rect
            x={w * 0.18}
            y={h * 0.18}
            width={w * 0.64}
            height={h * 0.64}
            rx={6}
            fill="#111e2e"
            stroke="#38bdf8"
            strokeWidth="1.8"
          />
          <rect
            x={w * 0.32}
            y={h * 0.32}
            width={w * 0.36}
            height={h * 0.36}
            rx={3}
            fill="#0c1522"
            stroke="#7dd3fc"
            strokeOpacity="0.6"
            strokeWidth="1"
          />
          <text
            x={w * 0.5}
            y={h * 0.54}
            textAnchor="middle"
            fill="#7dd3fc"
            fontSize="11"
            fontFamily="monospace"
            fontWeight="700"
          >
            NPU
          </text>
        </g>
      )}

      {obj.classId === 'drone' && (
        <g transform={`translate(${x}, ${y})`}>
          {/* Arms */}
          <line x1={w * 0.18} y1={h * 0.48} x2={w * 0.82} y2={h * 0.48} stroke="#a78bfa" strokeWidth="2.4" />
          {/* Rotors */}
          <ellipse cx={w * 0.18} cy={h * 0.34} rx={w * 0.15} ry={h * 0.08} fill="rgba(167,139,250,0.35)" stroke="#c4b5fd" strokeWidth="1.2" />
          <ellipse cx={w * 0.82} cy={h * 0.34} rx={w * 0.15} ry={h * 0.08} fill="rgba(167,139,250,0.35)" stroke="#c4b5fd" strokeWidth="1.2" />
          <line x1={w * 0.18} y1={h * 0.34} x2={w * 0.18} y2={h * 0.48} stroke="#c4b5fd" strokeWidth="1.8" />
          <line x1={w * 0.82} y1={h * 0.34} x2={w * 0.82} y2={h * 0.48} stroke="#c4b5fd" strokeWidth="1.8" />
          {/* Body */}
          <rect x={w * 0.34} y={h * 0.36} width={w * 0.32} height={h * 0.28} rx={7} fill="#1d1832" stroke="#a78bfa" strokeWidth="1.6" />
          <circle cx={w * 0.5} cy={h * 0.56} r={h * 0.09} fill="#34d399" />
          {/* Landing skids */}
          <path d={`M ${w * 0.36} ${h * 0.64} L ${w * 0.28} ${h * 0.84} M ${w * 0.64} ${h * 0.64} L ${w * 0.72} ${h * 0.84}`} stroke="#94a3b8" strokeWidth="1.8" />
        </g>
      )}
    </g>
  );
}

export function YoloSceneStage({
  sceneId,
  objects,
  pipeline,
  stage,
  nmsStepIndex,
  selectedCell,
  hoveredCandidateId,
  showGrid,
  onSelectCell,
  onMoveObject,
  onHoverCandidate,
}: YoloSceneStageProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const dragOffsetRef = useRef<{ dx: number; dy: number }>({ dx: 0, dy: 0 });

  const { gridSize, allCandidates, confPassed, nmsSteps, finalDetections } = pipeline;
  const cellW = VB_W / gridSize;
  const cellH = VB_H / gridSize;

  const candidateById = new Map<string, YoloCandidate>();
  for (const c of allCandidates) {
    candidateById.set(c.id, c);
  }

  const getNormalizedCoords = (e: React.PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current!;
    const rect = svg.getBoundingClientRect();
    return {
      nx: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      ny: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    };
  };

  const handleSvgPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const { nx, ny } = getNormalizedCoords(e);

    // Check if pointer grabbed one of the draggable objects (topmost first)
    for (let i = objects.length - 1; i >= 0; i--) {
      const obj = objects[i];
      if (
        nx >= obj.cx - obj.w / 2 &&
        nx <= obj.cx + obj.w / 2 &&
        ny >= obj.cy - obj.h / 2 &&
        ny <= obj.cy + obj.h / 2
      ) {
        e.currentTarget.setPointerCapture(e.pointerId);
        setDraggingId(obj.id);
        dragOffsetRef.current = { dx: obj.cx - nx, dy: obj.cy - ny };
        const cellX = Math.min(gridSize - 1, Math.max(0, Math.floor(obj.cx * gridSize)));
        const cellY = Math.min(gridSize - 1, Math.max(0, Math.floor(obj.cy * gridSize)));
        onSelectCell(cellX, cellY);
        return;
      }
    }

    // Otherwise select the clicked grid cell
    const cellX = Math.min(gridSize - 1, Math.max(0, Math.floor(nx * gridSize)));
    const cellY = Math.min(gridSize - 1, Math.max(0, Math.floor(ny * gridSize)));
    onSelectCell(cellX, cellY);
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingId) return;
    const { nx, ny } = getNormalizedCoords(e);
    const obj = objects.find((o) => o.id === draggingId);
    if (!obj) return;

    const halfW = obj.w / 2;
    const halfH = obj.h / 2;
    const nextCx = Math.max(halfW + 0.02, Math.min(1 - halfW - 0.02, nx + dragOffsetRef.current.dx));
    const nextCy = Math.max(halfH + 0.02, Math.min(1 - halfH - 0.02, ny + dragOffsetRef.current.dy));
    onMoveObject(draggingId, nextCx, nextCy);

    const cellX = Math.min(gridSize - 1, Math.max(0, Math.floor(nextCx * gridSize)));
    const cellY = Math.min(gridSize - 1, Math.max(0, Math.floor(nextCy * gridSize)));
    onSelectCell(cellX, cellY);
  };

  const handleSvgPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingId) return;
    setDraggingId(null);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const activeNmsStep =
    nmsSteps.length > 0 ? nmsSteps[Math.min(nmsStepIndex, nmsSteps.length - 1)] : null;

  const selectedCellCandidates = allCandidates.filter(
    (c) => c.cellX === selectedCell.x && c.cellY === selectedCell.y,
  );
  const selectedCellBest = selectedCellCandidates.reduce<YoloCandidate | null>(
    (best, cur) => (!best || cur.score > best.score ? cur : best),
    null,
  );

  return (
    <div className="relative overflow-hidden rounded-xl border border-white/[0.08] bg-[#0b0f15] shadow-[0_12px_36px_rgba(0,0,0,0.45)]">
      <div className="flex items-center justify-between border-b border-white/[0.06] px-4 py-2.5 text-xs text-slate-400">
        <span className="font-medium text-slate-200">
          {stage === 'grid' && '阶段 1：S×S 网格划分与多尺度 Anchor 候选框'}
          {stage === 'confidence' && '阶段 2：置信度阈值过滤（剔除背景噪声框）'}
          {stage === 'nms' &&
            `阶段 3：NMS 非极大值抑制（第 ${activeNmsStep ? activeNmsStep.stepIndex + 1 : 0} / ${nmsSteps.length} 轮）`}
          {stage === 'final' && '阶段 4：最终目标检测输出（单次前向 + 去重完成）'}
        </span>
        <span className="text-[11px] text-slate-500">可拖拽场景物体 · 点击网格查看解码</span>
      </div>

      <svg
        id="yolo-scene-svg"
        ref={svgRef}
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        onPointerDown={handleSvgPointerDown}
        onPointerMove={handleSvgPointerMove}
        onPointerUp={handleSvgPointerUp}
        onPointerCancel={handleSvgPointerUp}
        className="block h-auto w-full select-none touch-none"
      >
        {/* Stylized Backdrop */}
        <defs>
          <linearGradient id="yolo-sky" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#0a0e16" />
            <stop offset="100%" stopColor="#0f1622" />
          </linearGradient>
          <pattern
            id="iou-hatch"
            width="8"
            height="8"
            patternTransform="rotate(45 0 0)"
            patternUnits="userSpaceOnUse"
          >
            <line x1="0" y1="0" x2="0" y2="8" stroke="#f87171" strokeWidth="2.5" strokeOpacity="0.65" />
          </pattern>
        </defs>

        <rect width={VB_W} height={VB_H} fill="url(#yolo-sky)" />

        {sceneId === 'street' && (
          <g opacity="0.55">
            {/* Horizon + road */}
            <rect x="0" y="290" width={VB_W} height="210" fill="#111722" />
            <line x1="0" y1="290" x2={VB_W} y2="290" stroke="#1e293b" strokeWidth="1.5" />
            <line x1="0" y1="395" x2={VB_W} y2="395" stroke="#334155" strokeWidth="2" strokeDasharray="24 18" />
          </g>
        )}

        {sceneId === 'factory' && (
          <g opacity="0.5">
            {/* Conveyor rails */}
            <rect x="0" y="95" width={VB_W} height="310" fill="#0d131d" />
            <line x1="0" y1="95" x2={VB_W} y2="95" stroke="#1e3a5f" strokeWidth="2" />
            <line x1="0" y1="405" x2={VB_W} y2="405" stroke="#1e3a5f" strokeWidth="2" />
            <line x1="0" y1="250" x2={VB_W} y2="250" stroke="#1e293b" strokeWidth="1.5" strokeDasharray="12 10" />
          </g>
        )}

        {sceneId === 'overlap' && (
          <g opacity="0.45">
            <rect x="0" y="265" width={VB_W} height="235" fill="#101621" />
            <line x1="0" y1="265" x2={VB_W} y2="265" stroke="#1f2a3c" strokeWidth="1.5" />
          </g>
        )}

        {/* Draggable Scene Objects */}
        {objects.map((obj) => (
          <ObjectIllustration key={obj.id} obj={obj} isDragging={draggingId === obj.id} />
        ))}

        {/* S x S Grid Overlay */}
        {showGrid && (
          <g pointerEvents="none">
            {Array.from({ length: gridSize - 1 }, (_, idx) => {
              const i = idx + 1;
              return (
                <g key={i}>
                  <line
                    x1={i * cellW}
                    y1={0}
                    x2={i * cellW}
                    y2={VB_H}
                    stroke="rgba(148, 163, 184, 0.16)"
                    strokeWidth="1"
                  />
                  <line
                    x1={0}
                    y1={i * cellH}
                    x2={VB_W}
                    y2={i * cellH}
                    stroke="rgba(148, 163, 184, 0.16)"
                    strokeWidth="1"
                  />
                </g>
              );
            })}
          </g>
        )}

        {/* Highlight selected cell (cx, cy) */}
        {showGrid && (
          <g pointerEvents="none">
            <rect
              x={selectedCell.x * cellW}
              y={selectedCell.y * cellH}
              width={cellW}
              height={cellH}
              fill="rgba(52, 211, 153, 0.1)"
              stroke="#34d399"
              strokeWidth="1.6"
              strokeDasharray="4 2"
            />
            <text
              x={selectedCell.x * cellW + 5}
              y={selectedCell.y * cellH + 14}
              fill="#6ee7b7"
              fontSize="10"
              fontFamily="monospace"
            >
              ({selectedCell.x},{selectedCell.y})
            </text>
          </g>
        )}

        {/* STAGE 1: Grid centers + Anchor Priors on selected cell + All raw confident proposals */}
        {stage === 'grid' && (
          <g pointerEvents="none">
            {/* Show all candidate boxes above low visibility threshold softly */}
            {confPassed.map((c) => {
              const spec = YOLO_CLASS_MAP[c.classId];
              const isHovered = hoveredCandidateId === c.id;
              return (
                <rect
                  key={c.id}
                  x={c.rect.x1 * VB_W}
                  y={c.rect.y1 * VB_H}
                  width={(c.rect.x2 - c.rect.x1) * VB_W}
                  height={(c.rect.y2 - c.rect.y1) * VB_H}
                  fill="none"
                  stroke={spec.color}
                  strokeOpacity={isHovered ? 0.95 : 0.34}
                  strokeWidth={isHovered ? 2.4 : 1.1}
                />
              );
            })}

            {/* Render the 3 dashed Anchor priors centered on the selected cell */}
            {YOLO_ANCHORS.map((anchor) => {
              const ax = ((selectedCell.x + 0.5) / gridSize - anchor.w / 2) * VB_W;
              const ay = ((selectedCell.y + 0.5) / gridSize - anchor.h / 2) * VB_H;
              return (
                <rect
                  key={anchor.id}
                  x={ax}
                  y={ay}
                  width={anchor.w * VB_W}
                  height={anchor.h * VB_H}
                  fill="none"
                  stroke="#f5efa3"
                  strokeOpacity="0.65"
                  strokeWidth="1.2"
                  strokeDasharray="5 4"
                />
              );
            })}

            {/* Show exact offset vector from selected cell top-left (cx,cy) to best decoded center (bx,by) */}
            {selectedCellBest && (
              <g>
                <line
                  x1={selectedCell.x * cellW}
                  y1={selectedCell.y * cellH}
                  x2={selectedCellBest.bx * VB_W}
                  y2={selectedCellBest.by * VB_H}
                  stroke="#4ade80"
                  strokeWidth="2"
                />
                <circle
                  cx={selectedCellBest.bx * VB_W}
                  cy={selectedCellBest.by * VB_H}
                  r="4.5"
                  fill="#4ade80"
                  stroke="#090c11"
                  strokeWidth="1.5"
                />
              </g>
            )}

            {/* Responsible center cell markers for every object */}
            {objects.map((obj) => (
              <g key={obj.id}>
                <circle
                  cx={obj.cx * VB_W}
                  cy={obj.cy * VB_H}
                  r="4"
                  fill="#fef08a"
                  stroke="#090c11"
                  strokeWidth="1.4"
                />
              </g>
            ))}
          </g>
        )}

        {/* STAGE 2: Confidence Filtering (Rejected noise vs Surviving proposals) */}
        {stage === 'confidence' && (
          <g pointerEvents="none">
            {/* Show a clean sample of rejected background boxes so users see what gets discarded */}
            {allCandidates
              .filter((c) => !c.passedConf && c.score > 0.08)
              .slice(0, 48)
              .map((c) => (
                <rect
                  key={c.id}
                  x={c.rect.x1 * VB_W}
                  y={c.rect.y1 * VB_H}
                  width={(c.rect.x2 - c.rect.x1) * VB_W}
                  height={(c.rect.y2 - c.rect.y1) * VB_H}
                  fill="none"
                  stroke="rgba(148, 163, 184, 0.16)"
                  strokeWidth="0.9"
                  strokeDasharray="3 3"
                />
              ))}

            {/* Surviving proposals above confidence threshold */}
            {confPassed.map((c) => {
              const spec = YOLO_CLASS_MAP[c.classId];
              const isHovered = hoveredCandidateId === c.id;
              const rx = c.rect.x1 * VB_W;
              const ry = c.rect.y1 * VB_H;
              return (
                <g key={c.id}>
                  <rect
                    x={rx}
                    y={ry}
                    width={(c.rect.x2 - c.rect.x1) * VB_W}
                    height={(c.rect.y2 - c.rect.y1) * VB_H}
                    fill={isHovered ? spec.bgTint : 'none'}
                    stroke={spec.color}
                    strokeOpacity={isHovered ? 1 : 0.72}
                    strokeWidth={isHovered ? 2.8 : 1.5}
                  />
                  {isHovered && (
                    <g>
                      <rect x={rx} y={Math.max(4, ry - 18)} width="84" height="17" rx="4" fill="#090c11" stroke={spec.color} strokeWidth="1" />
                      <text x={rx + 5} y={Math.max(16, ry - 6)} fill={spec.color} fontSize="10" fontFamily="monospace">
                        {spec.label} {(c.score * 100).toFixed(0)}%
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </g>
        )}

        {/* STAGE 3: Step-by-Step NMS with exact Intersection (A ∩ B) shading and IoU pills */}
        {stage === 'nms' && activeNmsStep && (
          <g pointerEvents="none">
            {/* Earlier kept boxes from rounds < nmsStepIndex */}
            {nmsSteps.slice(0, activeNmsStep.stepIndex).map((step) => {
              const kept = candidateById.get(step.keptId);
              if (!kept) return null;
              const spec = YOLO_CLASS_MAP[kept.classId];
              return (
                <rect
                  key={kept.id}
                  x={kept.rect.x1 * VB_W}
                  y={kept.rect.y1 * VB_H}
                  width={(kept.rect.x2 - kept.rect.x1) * VB_W}
                  height={(kept.rect.y2 - kept.rect.y1) * VB_H}
                  fill="none"
                  stroke={spec.color}
                  strokeOpacity="0.65"
                  strokeWidth="2"
                />
              );
            })}

            {/* Remaining future candidate boxes not yet processed */}
            {confPassed
              .filter(
                (c) =>
                  c.nmsStepIndex === null || c.nmsStepIndex > activeNmsStep.stepIndex,
              )
              .map((c) => (
                <rect
                  key={c.id}
                  x={c.rect.x1 * VB_W}
                  y={c.rect.y1 * VB_H}
                  width={(c.rect.x2 - c.rect.x1) * VB_W}
                  height={(c.rect.y2 - c.rect.y1) * VB_H}
                  fill="none"
                  stroke="rgba(148, 163, 184, 0.28)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
              ))}

            {/* Current round comparisons: suppressed boxes + shaded Intersection A ∩ B */}
            {activeNmsStep.comparisons.map((comp) => {
              const cand = candidateById.get(comp.candidateId);
              if (!cand) return null;
              const isHovered = hoveredCandidateId === cand.id;
              const inter = comp.intersectionRect;
              return (
                <g key={cand.id}>
                  <rect
                    x={cand.rect.x1 * VB_W}
                    y={cand.rect.y1 * VB_H}
                    width={(cand.rect.x2 - cand.rect.x1) * VB_W}
                    height={(cand.rect.y2 - cand.rect.y1) * VB_H}
                    fill="none"
                    stroke={comp.suppressed ? '#f87171' : '#38bdf8'}
                    strokeOpacity={isHovered ? 1 : 0.85}
                    strokeWidth={isHovered ? 2.6 : 1.6}
                    strokeDasharray="5 3"
                  />
                  {inter && comp.suppressed && (
                    <rect
                      x={inter.x1 * VB_W}
                      y={inter.y1 * VB_H}
                      width={(inter.x2 - inter.x1) * VB_W}
                      height={(inter.y2 - inter.y1) * VB_H}
                      fill="url(#iou-hatch)"
                      fillOpacity={isHovered ? 0.95 : 0.42}
                    />
                  )}
                  {isHovered && inter && (
                    <g>
                      <rect
                        x={((inter.x1 + inter.x2) / 2) * VB_W - 46}
                        y={((inter.y1 + inter.y2) / 2) * VB_H - 11}
                        width="92"
                        height="22"
                        rx="5"
                        fill="#090c11"
                        stroke={comp.suppressed ? '#f87171' : '#38bdf8'}
                        strokeWidth="1.2"
                      />
                      <text
                        x={((inter.x1 + inter.x2) / 2) * VB_W}
                        y={((inter.y1 + inter.y2) / 2) * VB_H + 4}
                        textAnchor="middle"
                        fill={comp.suppressed ? '#fca5a5' : '#7dd3fc'}
                        fontSize="10.5"
                        fontFamily="monospace"
                        fontWeight="700"
                      >
                        IoU {comp.iou.toFixed(2)} {comp.suppressed ? '抑制' : '保留'}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}

            {/* Current round's winning box (★ 保留) */}
            {(() => {
              const kept = candidateById.get(activeNmsStep.keptId);
              if (!kept) return null;
              const spec = YOLO_CLASS_MAP[kept.classId];
              const rx = kept.rect.x1 * VB_W;
              const ry = kept.rect.y1 * VB_H;
              return (
                <g>
                  <rect
                    x={rx}
                    y={ry}
                    width={(kept.rect.x2 - kept.rect.x1) * VB_W}
                    height={(kept.rect.y2 - kept.rect.y1) * VB_H}
                    fill="rgba(52, 211, 153, 0.08)"
                    stroke="#4ade80"
                    strokeWidth="3"
                  />
                  <rect
                    x={rx}
                    y={Math.max(4, ry - 22)}
                    width="116"
                    height="20"
                    rx="4"
                    fill="#052e16"
                    stroke="#4ade80"
                    strokeWidth="1.2"
                  />
                  <text
                    x={rx + 7}
                    y={Math.max(18, ry - 8)}
                    fill="#86efac"
                    fontSize="11"
                    fontFamily="monospace"
                    fontWeight="700"
                  >
                    ★ 保留 {spec.label} {(kept.score * 100).toFixed(0)}%
                  </text>
                </g>
              );
            })()}
          </g>
        )}

        {/* STAGE 4: Final Clean Detection Boxes */}
        {stage === 'final' && (
          <g>
            {finalDetections.map((det) => {
              const spec = YOLO_CLASS_MAP[det.classId];
              const rx = det.rect.x1 * VB_W;
              const ry = det.rect.y1 * VB_H;
              const rw = (det.rect.x2 - det.rect.x1) * VB_W;
              const rh = (det.rect.y2 - det.rect.y1) * VB_H;
              const isHovered = hoveredCandidateId === det.id;

              return (
                <g
                  key={det.id}
                  onPointerEnter={() => onHoverCandidate(det.id)}
                  onPointerLeave={() => onHoverCandidate(null)}
                >
                  <rect
                    x={rx}
                    y={ry}
                    width={rw}
                    height={rh}
                    rx={3}
                    fill={isHovered ? spec.bgTint : 'none'}
                    stroke={spec.color}
                    strokeWidth={isHovered ? 3.2 : 2.4}
                  />
                  <rect
                    x={rx}
                    y={Math.max(4, ry - 21)}
                    width="96"
                    height="19"
                    rx="4"
                    fill="#090c11"
                    fillOpacity="0.92"
                    stroke={spec.color}
                    strokeWidth="1.2"
                  />
                  <text
                    x={rx + 6}
                    y={Math.max(17, ry - 8)}
                    fill={spec.color}
                    fontSize="11"
                    fontFamily="monospace"
                    fontWeight="700"
                  >
                    {spec.label} {(det.score * 100).toFixed(0)}%
                  </text>
                </g>
              );
            })}
          </g>
        )}
      </svg>
    </div>
  );
}
