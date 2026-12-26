import { useEffect, useMemo, useState } from 'react';
import {
  Pause,
  Play,
  RotateCcw,
  Shuffle,
  SkipBack,
  SkipForward,
  Zap,
} from 'lucide-react';
import {
  generatePresetMatrices,
  simulateSystolicArray,
  type DataflowMode,
  type PresetId,
} from './systolicEngine';
import { PeInspectorCard } from './PeInspectorCard';
import { SystolicStage } from './SystolicStage';

const PRESET_OPTIONS: { id: PresetId; label: string }[] = [
  { id: 'dense-int8', label: 'INT8 矩阵' },
  { id: 'sparse-npu', label: 'NPU 稀疏零值' },
  { id: 'conv-im2col', label: 'CNN 卷积展开' },
  { id: 'identity', label: '单位矩阵' },
];

export function SystolicArrayExperiment() {
  const [mode, setMode] = useState<DataflowMode>('weight-stationary');
  const [size, setSize] = useState<number>(4);
  const [preset, setPreset] = useState<PresetId>('dense-int8');
  const [seed, setSeed] = useState<number>(1);
  const [enableZeroSkip, setEnableZeroSkip] = useState<boolean>(false);
  const [cycle, setCycle] = useState<number>(2);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speedMs, setSpeedMs] = useState<number>(850);
  const [selectedPe, setSelectedPe] = useState<{ row: number; col: number }>({
    row: 1,
    col: 1,
  });

  const { matrixA, matrixW } = useMemo(
    () => generatePresetMatrices(size, preset, seed),
    [size, preset, seed],
  );

  const simulation = useMemo(
    () => simulateSystolicArray(matrixA, matrixW, mode, enableZeroSkip),
    [matrixA, matrixW, mode, enableZeroSkip],
  );

  // Clamp cycle & selected PE cleanly when array size changes
  const safeCycle = Math.min(cycle, simulation.totalCycles - 1);
  const safeSelectedPe = {
    row: Math.min(selectedPe.row, size - 1),
    col: Math.min(selectedPe.col, size - 1),
  };
  const snapshot = simulation.cycles[safeCycle];
  const inspectedPe = snapshot.pes[safeSelectedPe.row][safeSelectedPe.col];

  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      setCycle((prev) => {
        if (prev >= simulation.totalCycles - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, speedMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, speedMs, simulation.totalCycles]);

  const handleTogglePlay = () => {
    if (!isPlaying && safeCycle >= simulation.totalCycles - 1) {
      setCycle(0);
    }
    setIsPlaying((prev) => !prev);
  };

  const handlePresetChange = (nextPreset: PresetId) => {
    setPreset(nextPreset);
    if (nextPreset === 'sparse-npu') {
      setEnableZeroSkip(true);
    }
    setIsPlaying(false);
    setCycle(2);
  };

  const handleModeChange = (nextMode: DataflowMode) => {
    setMode(nextMode);
    setIsPlaying(false);
    setCycle(Math.min(2, simulation.totalCycles - 1));
  };

  const totalLogicalMacsSoFar = snapshot.cumulativeMacs + snapshot.cumulativeSkippedMacs;
  const skipSavingsPct =
    totalLogicalMacsSoFar > 0
      ? (snapshot.cumulativeSkippedMacs / totalLogicalMacsSoFar) * 100
      : 0;

  return (
    <div className="flex flex-col gap-4">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-0.5">
        <div className="flex items-center gap-2.5">
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            脉动阵列 PE 数据流
          </h2>
          <span className="rounded border border-emerald-500/30 bg-emerald-500/12 px-2 py-0.5 font-mono text-xs font-medium text-emerald-400">
            {mode === 'weight-stationary' ? 'TPU · WS' : 'NPU · OS'}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-xs text-slate-400">
          <span>
            C = A × W ({size}×{size})
          </span>
          <span className="hidden text-slate-600 sm:inline">·</span>
          <span className="text-emerald-400/90">
            数据复用 {simulation.reuseFactor}× (对抗内存墙)
          </span>
        </div>
      </div>

      {/* Architecture Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          {/* Mode Switcher */}
          <div className="inline-flex rounded-lg border border-white/[0.07] bg-[#0a0e14] p-0.5">
            <button
              id="systolic-mode-ws"
              type="button"
              onClick={() => handleModeChange('weight-stationary')}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                mode === 'weight-stationary'
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              权重驻留 (WS · TPU)
            </button>
            <button
              id="systolic-mode-os"
              type="button"
              onClick={() => handleModeChange('output-stationary')}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                mode === 'output-stationary'
                  ? 'bg-sky-500/20 text-sky-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              输出驻留 (OS · NPU)
            </button>
          </div>

          {/* Array Size */}
          <div className="inline-flex rounded-lg border border-white/[0.07] bg-[#0a0e14] p-0.5 font-mono text-xs">
            {[3, 4, 5].map((dim) => (
              <button
                key={dim}
                id={`systolic-size-${dim}`}
                type="button"
                onClick={() => {
                  setSize(dim);
                  setIsPlaying(false);
                  setCycle(Math.min(2, 3 * dim - 3));
                }}
                className={`rounded-md px-2 py-1 transition ${
                  size === dim
                    ? 'bg-white/10 font-semibold text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {dim}×{dim}
              </button>
            ))}
          </div>
        </div>

        {/* Presets + Zero-Skip Toggle */}
        <div className="flex flex-wrap items-center gap-2">
          {PRESET_OPTIONS.map((item) => (
            <button
              key={item.id}
              id={`systolic-preset-${item.id}`}
              type="button"
              onClick={() => handlePresetChange(item.id)}
              className={`rounded-md border px-2.5 py-1 text-xs transition ${
                preset === item.id
                  ? 'border-emerald-400/40 bg-emerald-500/12 text-emerald-300'
                  : 'border-white/[0.07] bg-[#141a24] text-slate-400 hover:border-white/15 hover:text-slate-200'
              }`}
            >
              {item.label}
            </button>
          ))}

          <button
            id="systolic-randomize-btn"
            type="button"
            onClick={() => {
              setSeed((s) => s + 1);
              setIsPlaying(false);
              setCycle(0);
            }}
            title="随机生成新矩阵"
            className="inline-flex items-center gap-1 rounded-md border border-white/[0.08] bg-[#141a24] px-2.5 py-1 text-xs text-slate-300 transition hover:border-white/20 hover:text-white"
          >
            <Shuffle className="h-3.5 w-3.5" />
            <span>换一组数</span>
          </button>

          <button
            id="systolic-zeroskip-toggle"
            type="button"
            role="switch"
            aria-checked={enableZeroSkip}
            onClick={() => setEnableZeroSkip((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition ${
              enableZeroSkip
                ? 'border-amber-400/45 bg-amber-500/15 text-amber-300'
                : 'border-white/[0.07] bg-[#141a24] text-slate-400 hover:text-slate-200'
            }`}
          >
            <Zap className="h-3.5 w-3.5" />
            <span>零值跳过</span>
          </button>
        </div>
      </div>

      {/* Main Workspace: Stage + Playback on Left, PE Microarchitecture Inspector on Right */}
      <div className="grid gap-4 xl:grid-cols-[1fr_360px] xl:items-start">
        <div className="flex flex-col gap-3">
          <SystolicStage
            snapshot={snapshot}
            selectedPe={safeSelectedPe}
            onSelectPe={(row, col) => setSelectedPe({ row, col })}
          />

          {/* Clock Transport Bar */}
          <div className="flex flex-wrap items-center gap-3 rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
            <div className="flex items-center gap-1.5">
              <button
                id="systolic-reset-btn"
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setCycle(0);
                }}
                title="回到周期 0"
                className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-white/[0.08] bg-[#161c26] text-slate-300 transition hover:border-white/20 hover:text-white"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
              <button
                id="systolic-prev-btn"
                type="button"
                disabled={safeCycle <= 0}
                onClick={() => {
                  setIsPlaying(false);
                  setCycle((c) => Math.max(0, c - 1));
                }}
                title="上一拍"
                className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-white/[0.08] bg-[#161c26] text-slate-300 transition hover:border-white/20 hover:text-white disabled:opacity-35"
              >
                <SkipBack className="h-3.5 w-3.5" />
              </button>
              <button
                id="systolic-play-btn"
                type="button"
                onClick={handleTogglePlay}
                className="inline-flex h-8 items-center gap-1.5 rounded-md bg-emerald-500 px-3 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
              >
                {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{isPlaying ? '暂停' : '播放'}</span>
              </button>
              <button
                id="systolic-next-btn"
                type="button"
                disabled={safeCycle >= simulation.totalCycles - 1}
                onClick={() => {
                  setIsPlaying(false);
                  setCycle((c) => Math.min(simulation.totalCycles - 1, c + 1));
                }}
                title="下一拍"
                className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-white/[0.08] bg-[#161c26] text-slate-300 transition hover:border-white/20 hover:text-white disabled:opacity-35"
              >
                <SkipForward className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="flex flex-1 items-center gap-3 min-w-[180px]">
              <span
                id="systolic-cycle-label"
                className="whitespace-nowrap font-mono text-xs font-semibold tabular-nums text-emerald-300"
              >
                Cycle T={safeCycle} / {simulation.totalCycles - 1}
              </span>
              <input
                id="systolic-cycle-slider"
                type="range"
                min={0}
                max={simulation.totalCycles - 1}
                step={1}
                value={safeCycle}
                onChange={(e) => {
                  setIsPlaying(false);
                  setCycle(Number(e.target.value));
                }}
                className="w-full accent-emerald-400"
              />
            </div>

            <div className="inline-flex rounded-md border border-white/[0.07] bg-[#0a0e14] p-0.5 font-mono text-[11px]">
              {[
                { label: '0.5×', ms: 1300 },
                { label: '1×', ms: 850 },
                { label: '2×', ms: 420 },
              ].map((opt) => (
                <button
                  key={opt.label}
                  type="button"
                  onClick={() => setSpeedMs(opt.ms)}
                  className={`rounded px-2 py-0.5 transition ${
                    speedMs === opt.ms
                      ? 'bg-white/10 text-white'
                      : 'text-slate-500 hover:text-slate-300'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <PeInspectorCard
          pe={inspectedPe}
          mode={mode}
          matrixA={matrixA}
          matrixW={matrixW}
          snapshot={snapshot}
        />
      </div>

      {/* Bottom Hardware Telemetry Strip */}
      <section
        aria-label="硬件运行指标"
        className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4"
      >
        <div className="rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
          <div className="text-[11px] text-slate-400">当前活跃 PE / 瞬时利用率</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono">
            <span id="systolic-active-pes" className="text-xl font-bold text-emerald-400 tabular-nums">
              {snapshot.activePeCount + snapshot.skippedPeCount}/{size * size}
            </span>
            <span className="text-xs text-slate-400 tabular-nums">
              ({snapshot.instantUtilization.toFixed(0)}%)
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            累计平均利用率 {snapshot.cumulativeUtilization.toFixed(1)}%
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
          <div className="text-[11px] text-slate-400">累计乘加运算 (MAC)</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono">
            <span id="systolic-mac-count" className="text-xl font-bold text-slate-100 tabular-nums">
              {snapshot.cumulativeMacs}
            </span>
            <span className="text-xs text-slate-500">/ {size * size * size} 总计</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            每个 PE 每拍可独立完成 1 次乘加
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
          <div className="text-[11px] text-slate-400">零值跳过节省 (Zero-Skip)</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono">
            <span
              id="systolic-skip-count"
              className={`text-xl font-bold tabular-nums ${
                snapshot.cumulativeSkippedMacs > 0 ? 'text-amber-300' : 'text-slate-400'
              }`}
            >
              {snapshot.cumulativeSkippedMacs} 次
            </span>
            <span className="text-xs text-slate-400 tabular-nums">
              ({skipSavingsPct.toFixed(1)}%)
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {enableZeroSkip ? '门控已开启：遇 0 跳过乘加省电' : '未开启：稠密 TPU 模式全量计算'}
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#10141b] px-4 py-3">
          <div className="text-[11px] text-slate-400">片外访存复用（对抗内存墙）</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono">
            <span className="text-xl font-bold text-sky-300 tabular-nums">
              {simulation.reuseFactor}×
            </span>
            <span className="text-xs text-slate-400 tabular-nums">
              {simulation.naiveMemoryReads} → {simulation.systolicBoundaryReads} 次读取
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            数据由边界注入后在 PE 间直接接力复用
          </div>
        </div>
      </section>
    </div>
  );
}
