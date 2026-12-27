import { useEffect, useMemo, useState } from 'react';
import {
  Grid3x3,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
} from 'lucide-react';
import {
  YOLO_ANCHORS,
  getPresetSceneObjects,
  runYoloPipeline,
  type SceneObject,
  type YoloSceneId,
  type YoloStage,
} from './yoloEngine';
import { YoloInspectorPanel } from './YoloInspectorPanel';
import { YoloSceneStage } from './YoloSceneStage';

const STAGE_TABS: { id: YoloStage; label: string }[] = [
  { id: 'grid', label: '1. 网格与 Anchor' },
  { id: 'confidence', label: '2. 置信度过滤' },
  { id: 'nms', label: '3. NMS 逐轮抑制' },
  { id: 'final', label: '4. 最终检测结果' },
];

const SCENE_PRESETS: { id: YoloSceneId; label: string }[] = [
  { id: 'street', label: '智慧道路街景' },
  { id: 'factory', label: 'FPGA 工业分拣' },
  { id: 'overlap', label: '密集重叠挑战' },
];

const GRID_OPTIONS = [
  { size: 5, label: '160×160 (5×5)' },
  { size: 7, label: '224×224 (7×7)' },
  { size: 10, label: '320×320 (10×10)' },
];

export function YoloNmsExperiment() {
  const [sceneId, setSceneId] = useState<YoloSceneId>('street');
  const [objects, setObjects] = useState<SceneObject[]>(() => getPresetSceneObjects('street'));
  const [gridSize, setGridSize] = useState<number>(10);
  const [stage, setStage] = useState<YoloStage>('nms');
  const [confThreshold, setConfThreshold] = useState<number>(0.35);
  const [iouThreshold, setIouThreshold] = useState<number>(0.45);
  const [nmsStepIndex, setNmsStepIndex] = useState<number>(0);
  const [isPlayingNms, setIsPlayingNms] = useState<boolean>(false);
  const [showGrid, setShowGrid] = useState<boolean>(true);
  const [hoveredCandidateId, setHoveredCandidateId] = useState<string | null>(null);
  const [selectedCell, setSelectedCell] = useState<{ x: number; y: number }>({ x: 3, y: 6 });

  const pipeline = useMemo(
    () => runYoloPipeline(objects, gridSize, confThreshold, iouThreshold),
    [objects, gridSize, confThreshold, iouThreshold],
  );

  const safeStepIndex =
    pipeline.nmsSteps.length > 0
      ? Math.min(nmsStepIndex, pipeline.nmsSteps.length - 1)
      : 0;
  const safeSelectedCell = {
    x: Math.min(selectedCell.x, gridSize - 1),
    y: Math.min(selectedCell.y, gridSize - 1),
  };

  useEffect(() => {
    if (!isPlayingNms || stage !== 'nms') return;
    if (pipeline.nmsSteps.length <= 1) {
      setIsPlayingNms(false);
      return;
    }
    const timer = window.setInterval(() => {
      setNmsStepIndex((prev) => {
        if (prev >= pipeline.nmsSteps.length - 1) {
          setIsPlayingNms(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1100);
    return () => window.clearInterval(timer);
  }, [isPlayingNms, stage, pipeline.nmsSteps.length]);

  const handleSelectScene = (nextScene: YoloSceneId) => {
    const nextObjects = getPresetSceneObjects(nextScene);
    setSceneId(nextScene);
    setObjects(nextObjects);
    setNmsStepIndex(0);
    setIsPlayingNms(false);
    if (nextObjects[0]) {
      setSelectedCell({
        x: Math.min(gridSize - 1, Math.floor(nextObjects[0].cx * gridSize)),
        y: Math.min(gridSize - 1, Math.floor(nextObjects[0].cy * gridSize)),
      });
    }
  };

  const handleMoveObject = (id: string, cx: number, cy: number) => {
    setObjects((prev) =>
      prev.map((obj) => (obj.id === id ? { ...obj, cx, cy } : obj)),
    );
  };

  const handleResetScene = () => {
    setObjects(getPresetSceneObjects(sceneId));
    setConfThreshold(0.35);
    setIouThreshold(0.45);
    setNmsStepIndex(0);
    setIsPlayingNms(false);
  };

  const headFloats = gridSize * gridSize * pipeline.tensorChannels;
  const headKb = (headFloats * 4) / 1024;
  const filterRatio =
    pipeline.totalRawBoxes > 0
      ? ((pipeline.totalRawBoxes - pipeline.confPassed.length) / pipeline.totalRawBoxes) * 100
      : 0;

  return (
    <div className="flex flex-col gap-4">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-0.5">
        <div className="flex items-center gap-2.5">
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            YOLO 网格 + NMS 目标检测
          </h2>
          <span className="rounded border border-emerald-500/30 bg-emerald-500/12 px-2 py-0.5 font-mono text-xs font-medium text-emerald-400">
            YOLOv2
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-xs text-slate-400">
          <span>
            {pipeline.inputResolution}×{pipeline.inputResolution} / Stride 32 → {gridSize}×{gridSize}×
            {YOLO_ANCHORS.length} Anchors
          </span>
          <span className="hidden text-slate-600 sm:inline">·</span>
          <span className="text-emerald-400/90">单次前向 + CPU 后处理 NMS</span>
        </div>
      </div>

      {/* Stage Stepper + Scene & Grid Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
        <div className="inline-flex flex-wrap rounded-lg border border-white/[0.07] bg-[#0a0e14] p-0.5">
          {STAGE_TABS.map((tab) => (
            <button
              key={tab.id}
              id={`yolo-stage-${tab.id}`}
              type="button"
              onClick={() => {
                setStage(tab.id);
                setIsPlayingNms(false);
                if (tab.id === 'nms') setNmsStepIndex(0);
              }}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                stage === tab.id
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {SCENE_PRESETS.map((sc) => (
            <button
              key={sc.id}
              id={`yolo-scene-${sc.id}`}
              type="button"
              onClick={() => handleSelectScene(sc.id)}
              className={`rounded-md border px-2.5 py-1 text-xs transition ${
                sceneId === sc.id
                  ? 'border-emerald-400/40 bg-emerald-500/12 text-emerald-300'
                  : 'border-white/[0.07] bg-[#141a24] text-slate-400 hover:border-white/15 hover:text-slate-200'
              }`}
            >
              {sc.label}
            </button>
          ))}

          <div className="inline-flex rounded-lg border border-white/[0.07] bg-[#0a0e14] p-0.5 font-mono text-[11px]">
            {GRID_OPTIONS.map((opt) => (
              <button
                key={opt.size}
                id={`yolo-grid-${opt.size}`}
                type="button"
                onClick={() => {
                  setGridSize(opt.size);
                  setNmsStepIndex(0);
                }}
                className={`rounded px-2 py-1 transition ${
                  gridSize === opt.size
                    ? 'bg-white/10 font-semibold text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Main 2-Column Workspace */}
      <div className="grid gap-4 xl:grid-cols-[1fr_360px] xl:items-start">
        <div className="flex flex-col gap-3">
          <YoloSceneStage
            sceneId={sceneId}
            objects={objects}
            pipeline={pipeline}
            stage={stage}
            nmsStepIndex={safeStepIndex}
            selectedCell={safeSelectedCell}
            hoveredCandidateId={hoveredCandidateId}
            showGrid={showGrid}
            onSelectCell={(x, y) => setSelectedCell({ x, y })}
            onMoveObject={handleMoveObject}
            onHoverCandidate={setHoveredCandidateId}
          />

          {/* Sliders + NMS Step Controls */}
          <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
            <div className="flex flex-wrap items-center gap-5">
              <label className="flex items-center gap-2.5 text-xs text-slate-300">
                <span>置信度阈值</span>
                <input
                  id="yolo-conf-slider"
                  type="range"
                  min={0.1}
                  max={0.85}
                  step={0.05}
                  value={confThreshold}
                  onChange={(e) => {
                    setConfThreshold(Number(e.target.value));
                    setNmsStepIndex(0);
                  }}
                  className="w-28 accent-emerald-400"
                />
                <span id="yolo-conf-val" className="w-9 font-mono text-emerald-300 tabular-nums">
                  {confThreshold.toFixed(2)}
                </span>
              </label>

              <label className="flex items-center gap-2.5 text-xs text-slate-300">
                <span>NMS IoU 阈值</span>
                <input
                  id="yolo-iou-slider"
                  type="range"
                  min={0.1}
                  max={0.85}
                  step={0.05}
                  value={iouThreshold}
                  onChange={(e) => {
                    setIouThreshold(Number(e.target.value));
                    setNmsStepIndex(0);
                  }}
                  className="w-28 accent-amber-400"
                />
                <span id="yolo-iou-val" className="w-9 font-mono text-amber-300 tabular-nums">
                  {iouThreshold.toFixed(2)}
                </span>
              </label>
            </div>

            <div className="flex items-center gap-2">
              {stage === 'nms' && pipeline.nmsSteps.length > 0 && (
                <div className="flex items-center gap-1.5 border-r border-white/10 pr-2.5">
                  <button
                    id="yolo-nms-prev"
                    type="button"
                    disabled={safeStepIndex <= 0}
                    onClick={() => {
                      setIsPlayingNms(false);
                      setNmsStepIndex((s) => Math.max(0, s - 1));
                    }}
                    title="上一轮 NMS"
                    className="inline-flex h-7 w-7 items-center justify-center rounded border border-white/[0.08] bg-[#161c26] text-slate-300 hover:text-white disabled:opacity-35"
                  >
                    <SkipBack className="h-3.5 w-3.5" />
                  </button>
                  <button
                    id="yolo-nms-play"
                    type="button"
                    onClick={() => {
                      if (!isPlayingNms && safeStepIndex >= pipeline.nmsSteps.length - 1) {
                        setNmsStepIndex(0);
                      }
                      setIsPlayingNms((p) => !p);
                    }}
                    className="inline-flex h-7 items-center gap-1 rounded bg-emerald-500 px-2.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
                  >
                    {isPlayingNms ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                    <span>
                      {safeStepIndex + 1}/{pipeline.nmsSteps.length} 轮
                    </span>
                  </button>
                  <button
                    id="yolo-nms-next"
                    type="button"
                    disabled={safeStepIndex >= pipeline.nmsSteps.length - 1}
                    onClick={() => {
                      setIsPlayingNms(false);
                      setNmsStepIndex((s) => Math.min(pipeline.nmsSteps.length - 1, s + 1));
                    }}
                    title="下一轮 NMS"
                    className="inline-flex h-7 w-7 items-center justify-center rounded border border-white/[0.08] bg-[#161c26] text-slate-300 hover:text-white disabled:opacity-35"
                  >
                    <SkipForward className="h-3.5 w-3.5" />
                  </button>
                </div>
              )}

              <button
                id="yolo-grid-toggle"
                type="button"
                onClick={() => setShowGrid((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs transition ${
                  showGrid
                    ? 'border-emerald-400/40 bg-emerald-500/12 text-emerald-300'
                    : 'border-white/[0.07] bg-[#141a24] text-slate-400'
                }`}
              >
                <Grid3x3 className="h-3.5 w-3.5" />
                <span>网格</span>
              </button>

              <button
                id="yolo-reset-btn"
                type="button"
                onClick={handleResetScene}
                title="重置场景与阈值"
                className="inline-flex items-center gap-1 rounded-md border border-white/[0.08] bg-[#141a24] px-2 py-1 text-xs text-slate-300 hover:border-white/20 hover:text-white"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>重置</span>
              </button>
            </div>
          </div>
        </div>

        <YoloInspectorPanel
          pipeline={pipeline}
          stage={stage}
          nmsStepIndex={safeStepIndex}
          iouThreshold={iouThreshold}
          selectedCell={safeSelectedCell}
          hoveredCandidateId={hoveredCandidateId}
          onHoverCandidate={setHoveredCandidateId}
        />
      </div>

      {/* Bottom FPGA / Hardware-Software Co-Design Telemetry Strip */}
      <section aria-label="YOLO 检测统计" className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
          <div className="text-[11px] text-slate-400">NPU/FPGA 输出张量（32× 下采样）</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono">
            <span className="text-xl font-bold text-sky-300 tabular-nums">
              {gridSize}×{gridSize}×{pipeline.tensorChannels}
            </span>
            <span className="text-xs text-slate-400">({headKb.toFixed(1)} KB)</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            全卷积输出极小，直接经 DDR 交给 CPU 解码
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
          <div className="text-[11px] text-slate-400">置信度过滤率 (Conf ≥ {confThreshold.toFixed(2)})</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono">
            <span className="text-xl font-bold text-amber-300 tabular-nums">
              {filterRatio.toFixed(1)}%
            </span>
            <span className="text-xs text-slate-400 tabular-nums">
              {pipeline.totalRawBoxes} → {pipeline.confPassed.length} 框
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            瞬间剔除绝大多数背景网格候选框
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
          <div className="text-[11px] text-slate-400">NMS 非极大值抑制结果</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono">
            <span id="yolo-final-count" className="text-xl font-bold text-emerald-400 tabular-nums">
              {pipeline.finalDetections.length} 个目标
            </span>
            <span className="text-xs text-red-400 tabular-nums">
              (抑制 {pipeline.suppressedCount} 重复框)
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            按类别分别比较 IoU，避免跨类误删
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
          <div className="text-[11px] text-slate-400">软硬件协同分工</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono">
            <span className="text-base font-bold text-slate-100">CNN→NPU · NMS→CPU</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            输入分辨率可按 32 的倍数由 CPU 动态切换
          </div>
        </div>
      </section>
    </div>
  );
}
