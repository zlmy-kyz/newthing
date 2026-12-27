import { Crosshair, Filter } from 'lucide-react';
import {
  YOLO_ANCHORS,
  YOLO_CLASS_MAP,
  sigmoid,
  type YoloCandidate,
  type YoloPipelineResult,
  type YoloStage,
} from './yoloEngine';

interface YoloInspectorPanelProps {
  pipeline: YoloPipelineResult;
  stage: YoloStage;
  nmsStepIndex: number;
  iouThreshold: number;
  selectedCell: { x: number; y: number };
  hoveredCandidateId: string | null;
  onHoverCandidate: (id: string | null) => void;
}

export function YoloInspectorPanel({
  pipeline,
  stage,
  nmsStepIndex,
  iouThreshold,
  selectedCell,
  hoveredCandidateId,
  onHoverCandidate,
}: YoloInspectorPanelProps) {
  const { gridSize, totalRawBoxes, allCandidates, confPassed, nmsSteps, finalDetections, suppressedCount } =
    pipeline;

  const candidateById = new Map<string, YoloCandidate>();
  for (const c of allCandidates) {
    candidateById.set(c.id, c);
  }

  const cellCandidates = allCandidates
    .filter((c) => c.cellX === selectedCell.x && c.cellY === selectedCell.y)
    .sort((a, b) => b.score - a.score);
  const topCellCand = cellCandidates[0];
  const topAnchor = topCellCand ? YOLO_ANCHORS[topCellCand.anchorId] : YOLO_ANCHORS[1];

  const activeNmsStep =
    nmsSteps.length > 0 ? nmsSteps[Math.min(nmsStepIndex, nmsSteps.length - 1)] : null;
  const activeKept = activeNmsStep ? candidateById.get(activeNmsStep.keptId) ?? null : null;

  return (
    <aside
      aria-label="YOLO 解码与 NMS 检视面板"
      className="flex flex-col gap-3.5 rounded-xl border border-white/[0.08] bg-[#10141b] p-4 shadow-[0_12px_36px_rgba(0,0,0,0.45)]"
    >
      {/* Pipeline Funnel Summary */}
      <div>
        <div className="mb-2 flex items-center justify-between text-xs">
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-200">
            <Filter className="h-3.5 w-3.5 text-emerald-400" />
            <span>候选框漏斗统计</span>
          </span>
          <span className="font-mono text-[10px] text-slate-500">单次前向推理</span>
        </div>

        <div className="grid grid-cols-4 gap-1.5 font-mono text-center">
          <div className="rounded-lg border border-white/[0.06] bg-[#0a0e14] p-2">
            <div className="text-[10px] text-slate-500">原始框</div>
            <div id="yolo-funnel-raw" className="mt-0.5 text-sm font-bold text-slate-200 tabular-nums">
              {totalRawBoxes}
            </div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-[#0a0e14] p-2">
            <div className="text-[10px] text-slate-500">过阈值</div>
            <div id="yolo-funnel-conf" className="mt-0.5 text-sm font-bold text-amber-300 tabular-nums">
              {confPassed.length}
            </div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-[#0a0e14] p-2">
            <div className="text-[10px] text-slate-500">NMS抑制</div>
            <div id="yolo-funnel-suppressed" className="mt-0.5 text-sm font-bold text-red-400 tabular-nums">
              -{suppressedCount}
            </div>
          </div>
          <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-2">
            <div className="text-[10px] text-emerald-300/80">最终检出</div>
            <div id="yolo-funnel-final" className="mt-0.5 text-sm font-bold text-emerald-300 tabular-nums">
              {finalDetections.length}
            </div>
          </div>
        </div>
      </div>

      {/* Contextual Deep-Dive: NMS IoU Breakdown in Stage 3, else Cell YOLOv2 Decoding Equations */}
      {stage === 'nms' && activeNmsStep && activeKept ? (
        <div className="rounded-lg border border-white/[0.07] bg-[#0a0e14] p-3">
          <div className="mb-2 flex items-center justify-between">
            <span className="font-mono text-xs font-semibold text-emerald-300">
              NMS 第 {activeNmsStep.stepIndex + 1} 轮 · IoU 抑制明细
            </span>
            <span className="font-mono text-[10px] text-slate-400">
              阈值 {iouThreshold.toFixed(2)}
            </span>
          </div>

          <div className="mb-2.5 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 font-mono text-[11px] text-emerald-200">
            ★ 保留最高分框：Cell({activeKept.cellX},{activeKept.cellY}) ·{' '}
            {YOLO_CLASS_MAP[activeKept.classId].label} {(activeKept.score * 100).toFixed(1)}%
          </div>

          {activeNmsStep.comparisons.length === 0 ? (
            <p className="py-2 text-xs text-slate-500">
              本轮无其他重叠同类候选框，直接保留该目标。
            </p>
          ) : (
            <div className="flex max-h-[168px] flex-col gap-1.5 overflow-y-auto pr-1">
              {activeNmsStep.comparisons.map((comp) => {
                const cand = candidateById.get(comp.candidateId);
                if (!cand) return null;
                const pct = Math.min(100, comp.iou * 100);
                const threshPct = iouThreshold * 100;
                const isHovered = hoveredCandidateId === cand.id;
                return (
                  <div
                    key={cand.id}
                    onMouseEnter={() => onHoverCandidate(cand.id)}
                    onMouseLeave={() => onHoverCandidate(null)}
                    className={`rounded-md border px-2.5 py-1.5 transition ${
                      isHovered
                        ? 'border-white/30 bg-white/[0.07]'
                        : 'border-white/[0.06] bg-[#10151f]'
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono text-[10.5px]">
                      <span className="text-slate-300">
                        Cell({cand.cellX},{cand.cellY}) A{cand.anchorId} · {(cand.score * 100).toFixed(0)}%
                      </span>
                      <span className={comp.suppressed ? 'font-semibold text-red-400' : 'text-sky-300'}>
                        IoU {comp.iou.toFixed(2)} {comp.suppressed ? '→ 抑制' : '< 阈值'}
                      </span>
                    </div>
                    <div className="relative mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full ${comp.suppressed ? 'bg-red-400' : 'bg-sky-400'}`}
                        style={{ width: `${pct}%` }}
                      />
                      <div
                        className="absolute top-0 h-full w-0.5 bg-amber-300"
                        style={{ left: `${threshPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      ) : (
        <div className="rounded-lg border border-white/[0.07] bg-[#0a0e14] p-3">
          <div className="mb-2 flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-emerald-300">
              <Crosshair className="h-3.5 w-3.5" />
              <span>
                网格 Cell({selectedCell.x},{selectedCell.y}) 解码公式
              </span>
            </span>
            <span className="font-mono text-[10px] text-slate-500">
              {topAnchor.name}
            </span>
          </div>

          {topCellCand && (
            <div className="space-y-1.5 font-mono text-[11px] text-slate-300">
              <div className="flex justify-between rounded bg-[#111621] px-2 py-1">
                <span className="text-slate-400">bx = (σ(tx)+cx)/S</span>
                <span className="text-emerald-300">
                  ({sigmoid(topCellCand.tx).toFixed(2)}+{topCellCand.cellX})/{gridSize} ={' '}
                  {topCellCand.bx.toFixed(2)}
                </span>
              </div>
              <div className="flex justify-between rounded bg-[#111621] px-2 py-1">
                <span className="text-slate-400">by = (σ(ty)+cy)/S</span>
                <span className="text-emerald-300">
                  ({sigmoid(topCellCand.ty).toFixed(2)}+{topCellCand.cellY})/{gridSize} ={' '}
                  {topCellCand.by.toFixed(2)}
                </span>
              </div>
              <div className="flex justify-between rounded bg-[#111621] px-2 py-1">
                <span className="text-slate-400">bw, bh = p·exp(t)</span>
                <span className="text-sky-300">
                  {topCellCand.bw.toFixed(2)} × {topCellCand.bh.toFixed(2)}
                </span>
              </div>
              <div className="flex justify-between rounded bg-[#111621] px-2 py-1">
                <span className="text-slate-400">Score = Obj × Cls</span>
                <span className="font-semibold text-amber-300">
                  {topCellCand.objectness.toFixed(2)} × {topCellCand.classProb.toFixed(2)} ={' '}
                  {(topCellCand.score * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          )}

          {/* 3 Anchors in selected cell */}
          <div className="mt-2.5 grid grid-cols-3 gap-1.5 font-mono text-[10px]">
            {cellCandidates.map((cand) => (
              <div
                key={cand.id}
                onMouseEnter={() => onHoverCandidate(cand.id)}
                onMouseLeave={() => onHoverCandidate(null)}
                className={`rounded border px-1.5 py-1 text-center transition ${
                  cand.passedConf
                    ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-200'
                    : 'border-white/[0.05] bg-[#10151f] text-slate-500'
                }`}
              >
                <div>A{cand.anchorId} · {YOLO_CLASS_MAP[cand.classId].label}</div>
                <div className="font-semibold">{(cand.score * 100).toFixed(0)}%</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Ranked Candidate Queue */}
      <div className="flex flex-col">
        <div className="mb-1.5 flex items-center justify-between text-xs">
          <span className="font-medium text-slate-300">置信度排序队列（Top 10）</span>
          <span className="font-mono text-[10px] text-slate-500">悬停高亮框</span>
        </div>

        <div className="flex max-h-[162px] flex-col gap-1 overflow-y-auto pr-1">
          {confPassed.slice(0, 10).map((cand) => {
            const spec = YOLO_CLASS_MAP[cand.classId];
            const isHovered = hoveredCandidateId === cand.id;
            return (
              <button
                key={cand.id}
                type="button"
                onMouseEnter={() => onHoverCandidate(cand.id)}
                onMouseLeave={() => onHoverCandidate(null)}
                className={`flex items-center justify-between rounded-md border px-2.5 py-1.5 text-left font-mono text-[11px] transition ${
                  isHovered
                    ? 'border-white/30 bg-white/[0.08]'
                    : 'border-white/[0.05] bg-[#0b0f16] hover:border-white/15'
                }`}
              >
                <span className="flex items-center gap-1.5">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: spec.color }}
                  />
                  <span className="text-slate-200">{spec.label}</span>
                  <span className="text-[10px] text-slate-500">
                    ({cand.cellX},{cand.cellY})
                  </span>
                </span>

                <span className="flex items-center gap-2">
                  <span className="text-slate-300 tabular-nums">
                    {(cand.score * 100).toFixed(1)}%
                  </span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[9.5px] ${
                      cand.nmsStatus === 'kept'
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : 'bg-red-500/15 text-red-300'
                    }`}
                  >
                    {cand.nmsStatus === 'kept'
                      ? '保留'
                      : `抑制 ${cand.suppressedIou?.toFixed(2) ?? ''}`}
                  </span>
                </span>
              </button>
            );
          })}
          {confPassed.length === 0 && (
            <div className="rounded-md border border-dashed border-white/10 py-4 text-center text-xs text-slate-500">
              当前置信度阈值过高，无候选框通过过滤
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
