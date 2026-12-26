import { ArrowDown, ArrowRight } from 'lucide-react';
import type { CycleSnapshot, PeCycleState } from './systolicEngine';

interface SystolicStageProps {
  snapshot: CycleSnapshot;
  selectedPe: { row: number; col: number };
  onSelectPe: (row: number, col: number) => void;
}

function peCardStyle(pe: PeCycleState, isSelected: boolean): string {
  const ring = isSelected ? 'ring-2 ring-emerald-300/90 ring-offset-1 ring-offset-[#0c1016]' : '';
  if (pe.status === 'active') {
    return `${ring} border-emerald-400/60 bg-gradient-to-br from-emerald-500/20 via-[#10231e] to-[#0d1717] shadow-[0_0_20px_rgba(52,211,153,0.18)]`;
  }
  if (pe.status === 'zero-skip') {
    return `${ring} border-amber-400/55 border-dashed bg-gradient-to-br from-amber-500/14 via-[#1c1912] to-[#111318]`;
  }
  if (pe.status === 'done') {
    return `${ring} border-sky-400/30 bg-[#111824]`;
  }
  return `${ring} border-white/[0.08] bg-[#10141c] hover:border-white/20`;
}

export function SystolicStage({
  snapshot,
  selectedPe,
  onSelectPe,
}: SystolicStageProps) {
  const { size: n, mode, pes, leftFeeders, topFeeders, justCompleted } = snapshot;
  const isWs: boolean = mode === 'weight-stationary';

  // Organize upcoming feeder queues by lane for crisp FIFO staircase rendering
  const visibleFifoDepth = Math.min(n + 1, 5);
  const leftByRow: (typeof leftFeeders)[] = Array.from({ length: n }, () => []);
  const topByCol: (typeof topFeeders)[] = Array.from({ length: n }, () => []);

  for (const tok of leftFeeders) {
    if (tok.lead < visibleFifoDepth) {
      leftByRow[tok.lane].push(tok);
    }
  }
  for (const tok of topFeeders) {
    if (tok.lead < visibleFifoDepth) {
      topByCol[tok.lane].push(tok);
    }
  }

  const emittedByCol = new Map<number, (typeof justCompleted)[number]>();
  for (const item of justCompleted) {
    emittedByCol.set(item.col, item);
  }

  return (
    <div className="overflow-x-auto rounded-xl border border-white/[0.08] bg-[#0c1016] p-4 shadow-[0_12px_36px_rgba(0,0,0,0.45)]">
      <div className="min-w-[540px]">
        {/* Top Feeder Lanes (Weight Skew Queue in OS, P_in=0 Injectors in WS) */}
        <div
          className="mb-2 grid items-end gap-2"
          style={{ gridTemplateColumns: `128px repeat(${n}, minmax(0, 1fr))` }}
        >
          <div className="flex flex-col justify-end pb-1 text-right font-mono text-[10px] text-slate-500">
            <span>{isWs ? '顶部部分和入口' : '顶部权重队列 W'}</span>
            <span className="text-[9px] text-slate-600">
              {isWs ? 'P_in = 0 (↓)' : '对角偏斜入队 (↓)'}
            </span>
          </div>

          {Array.from({ length: n }, (_, col) => {
            const laneTokens = topByCol[col];
            const leadMap = new Map(laneTokens.map((tok) => [tok.lead, tok]));
            const depth = isWs ? 1 : Math.min(n, 4);

            return (
              <div key={col} className="flex flex-col items-center gap-1">
                {Array.from({ length: depth }, (_, idx) => {
                  const lead = depth - 1 - idx;
                  const tok = leadMap.get(lead);
                  const isEnteringNow = lead === 0 && tok !== undefined;
                  return (
                    <div
                      key={lead}
                      className={`flex h-6 w-full max-w-[82px] items-center justify-center rounded border font-mono text-[10px] tabular-nums transition-all ${
                        isEnteringNow
                          ? isWs
                            ? 'border-emerald-400/50 bg-emerald-500/15 font-semibold text-emerald-300'
                            : 'border-sky-400/60 bg-sky-500/20 font-semibold text-sky-200 shadow-[0_0_12px_rgba(56,189,248,0.2)]'
                          : tok
                            ? 'border-sky-400/20 bg-sky-500/[0.07] text-sky-300/80'
                            : 'border-white/[0.03] bg-transparent text-slate-700'
                      }`}
                    >
                      {tok ? (isWs ? 'P=0' : `${tok.value}`) : '·'}
                    </div>
                  );
                })}
                <ArrowDown
                  className={`h-3 w-3 ${
                    leadMap.has(0)
                      ? isWs
                        ? 'text-emerald-400'
                        : 'text-sky-400'
                      : 'text-slate-700'
                  }`}
                />
              </div>
            );
          })}
        </div>

        {/* Left Activation Skew Queue + N x N PE Array */}
        <div className="flex flex-col gap-2">
          {pes.map((rowStates, row) => {
            const rowTokens = leftByRow[row];
            const leadMap = new Map(rowTokens.map((tok) => [tok.lead, tok]));
            const depth = Math.min(n, 4);

            return (
              <div
                key={row}
                className="grid items-center gap-2"
                style={{ gridTemplateColumns: `128px repeat(${n}, minmax(0, 1fr))` }}
              >
                {/* Left skewed FIFO lane for row */}
                <div className="flex items-center justify-end gap-1">
                  {Array.from({ length: depth }, (_, idx) => {
                    const lead = depth - 1 - idx;
                    const tok = leadMap.get(lead);
                    const isEnteringNow = lead === 0 && tok !== undefined;
                    return (
                      <div
                        key={lead}
                        title={tok ? `${tok.label} = ${tok.value}` : undefined}
                        className={`flex h-7 w-7 items-center justify-center rounded border font-mono text-[11px] tabular-nums transition-all ${
                          isEnteringNow
                            ? 'border-amber-300/70 bg-amber-300/20 font-bold text-amber-100 shadow-[0_0_12px_rgba(245,239,163,0.22)]'
                            : tok
                              ? 'border-amber-300/20 bg-amber-300/[0.06] text-amber-200/80'
                              : 'border-white/[0.03] bg-transparent text-slate-700'
                        }`}
                      >
                        {tok ? tok.value : '·'}
                      </div>
                    );
                  })}
                  <ArrowRight
                    className={`h-3 w-3 shrink-0 ${
                      leadMap.has(0) ? 'text-amber-300' : 'text-slate-700'
                    }`}
                  />
                </div>

                {/* PE cells along this row */}
                {rowStates.map((pe) => {
                  const isSelected = selectedPe.row === pe.row && selectedPe.col === pe.col;
                  const multRight = isWs ? pe.stationary : pe.topIn;

                  return (
                    <button
                      key={`${pe.row}-${pe.col}`}
                      id={`pe-cell-${pe.row}-${pe.col}`}
                      type="button"
                      onClick={() => onSelectPe(pe.row, pe.col)}
                      className={`group relative flex min-h-[78px] flex-col justify-between rounded-lg border p-2 text-left transition-all duration-200 ${peCardStyle(
                        pe,
                        isSelected,
                      )}`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-mono text-[9.5px] text-slate-500">
                          PE[{pe.row},{pe.col}]
                        </span>
                        <span
                          className={`rounded px-1 py-0.2 font-mono text-[9.5px] font-medium tabular-nums ${
                            isWs
                              ? 'bg-sky-500/15 text-sky-300'
                              : pe.status === 'done'
                                ? 'bg-emerald-500/20 text-emerald-200'
                                : 'bg-emerald-500/10 text-emerald-300/90'
                          }`}
                        >
                          {isWs ? `W=${pe.stationary}` : `Acc=${pe.stationary}`}
                        </span>
                      </div>

                      <div className="my-1 flex items-center justify-center font-mono text-xs tabular-nums">
                        {pe.status === 'active' && pe.leftIn !== null && multRight !== null ? (
                          <span className="font-semibold text-slate-100">
                            <span className="text-amber-200">{pe.leftIn}</span>×
                            <span className="text-sky-300">{multRight}</span>
                            <span className="ml-1 text-emerald-300">
                              ={pe.product}
                            </span>
                          </span>
                        ) : pe.status === 'zero-skip' ? (
                          <span className="text-[11px] font-medium text-amber-300">
                            跳过 0 (省电)
                          </span>
                        ) : pe.status === 'done' ? (
                          <span className="text-[11px] text-sky-300/80">
                            {isWs ? '已排空' : `C=${pe.stationary}`}
                          </span>
                        ) : (
                          <span className="text-[11px] text-slate-600">空闲</span>
                        )}
                      </div>

                      <div className="flex items-center justify-between font-mono text-[9.5px] tabular-nums">
                        <span
                          className={
                            pe.bottomOut !== null
                              ? isWs
                                ? 'text-emerald-400'
                                : 'text-sky-400'
                              : 'text-slate-700'
                          }
                        >
                          ↓{pe.bottomOut !== null ? pe.bottomOut : '·'}
                        </span>
                        <span
                          className={
                            pe.rightOut !== null ? 'text-amber-200/90' : 'text-slate-700'
                          }
                        >
                          →{pe.rightOut !== null ? pe.rightOut : '·'}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            );
          })}
        </div>

        {/* Bottom Output Collector Row */}
        <div
          className="mt-2.5 grid items-center gap-2 border-t border-white/[0.06] pt-2.5"
          style={{ gridTemplateColumns: `128px repeat(${n}, minmax(0, 1fr))` }}
        >
          <div className="text-right font-mono text-[10px] text-slate-500">
            {isWs ? '底部结果流出 C' : '片内驻留锁存 C'}
          </div>

          {Array.from({ length: n }, (_, col) => {
            const emitted = emittedByCol.get(col);
            return (
              <div
                key={col}
                className={`flex h-7 items-center justify-center rounded-md border font-mono text-[11px] tabular-nums transition-all ${
                  emitted
                    ? 'border-emerald-400/60 bg-emerald-500/20 font-bold text-emerald-200 shadow-[0_0_14px_rgba(52,211,153,0.28)]'
                    : 'border-white/[0.05] bg-[#10141c] text-slate-600'
                }`}
              >
                {emitted ? `C[${emitted.row},${emitted.col}]=${emitted.value}` : '—'}
              </div>
            );
          })}
        </div>
      </div>

      {/* Legend */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.05] pt-2.5 text-[11px] text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-200" />
            <span>水平流入: 激活 A (→)</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className={`h-2 w-2 rounded-full ${isWs ? 'bg-emerald-400' : 'bg-sky-400'}`} />
            <span>{isWs ? '垂直累加: 部分和 P (↓)' : '垂直流入: 权重 W (↓)'}</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full border border-dashed border-amber-400 bg-amber-500/30" />
            <span>NPU 零值跳过</span>
          </span>
        </div>
        <span className="text-slate-500">点击任意 PE 单元可查看内部电路</span>
      </div>
    </div>
  );
}
