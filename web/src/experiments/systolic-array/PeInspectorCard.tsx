import { Cpu } from 'lucide-react';
import type { CycleSnapshot, DataflowMode, PeCycleState } from './systolicEngine';

interface PeInspectorCardProps {
  pe: PeCycleState;
  mode: DataflowMode;
  matrixA: number[][];
  matrixW: number[][];
  snapshot: CycleSnapshot;
}

function statusBadge(status: PeCycleState['status']) {
  if (status === 'active') {
    return {
      text: '计算中 MAC',
      cls: 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300',
    };
  }
  if (status === 'zero-skip') {
    return {
      text: '零值跳过 SKIP',
      cls: 'border-amber-400/40 bg-amber-500/15 text-amber-300',
    };
  }
  if (status === 'done') {
    return {
      text: '已完成 DONE',
      cls: 'border-sky-400/35 bg-sky-500/10 text-sky-300',
    };
  }
  return {
    text: '等待数据 IDLE',
    cls: 'border-white/10 bg-white/[0.04] text-slate-400',
  };
}

function MatrixGrid({
  title,
  accentClass,
  values,
  highlightPredicate,
  justCompletedSet,
}: {
  title: string;
  accentClass: string;
  values: (number | null)[][];
  highlightPredicate?: (r: number, c: number) => boolean;
  justCompletedSet?: Set<string>;
}) {
  const n = values.length;
  return (
    <div className="flex flex-col gap-1.5">
      <span className={`font-mono text-[11px] font-medium ${accentClass}`}>{title}</span>
      <div
        className="grid gap-1 rounded-lg border border-white/[0.06] bg-[#090c11] p-1.5"
        style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}
      >
        {values.map((row, r) =>
          row.map((val, c) => {
            const key = `${r}-${c}`;
            const isJustDone = justCompletedSet?.has(key) ?? false;
            const isHighlighted = highlightPredicate?.(r, c) ?? false;
            return (
              <div
                key={key}
                className={`flex h-7 items-center justify-center rounded font-mono text-[11px] tabular-nums transition-colors ${
                  isJustDone
                    ? 'bg-emerald-400/25 font-bold text-emerald-200 ring-1 ring-emerald-400/70'
                    : isHighlighted
                      ? 'bg-amber-300/20 font-semibold text-amber-200 ring-1 ring-amber-300/50'
                      : val === null
                        ? 'bg-white/[0.02] text-slate-600'
                        : 'bg-white/[0.04] text-slate-200'
                }`}
              >
                {val === null ? '·' : val}
              </div>
            );
          }),
        )}
      </div>
    </div>
  );
}

export function PeInspectorCard({
  pe,
  mode,
  matrixA,
  matrixW,
  snapshot,
}: PeInspectorCardProps) {
  const badge = statusBadge(pe.status);
  const isWs = mode === 'weight-stationary';
  const isBusy = pe.status === 'active' || pe.status === 'zero-skip';

  const multLeft = pe.leftIn;
  const multRight = isWs ? pe.stationary : pe.topIn;
  const addPrev = isWs
    ? pe.topIn
    : pe.product !== null
      ? pe.stationary - pe.product
      : pe.stationary;

  const justCompletedSet = new Set(
    snapshot.justCompleted.map((item) => `${item.row}-${item.col}`),
  );

  // Highlight active operands for the currently selected PE
  const highlightA = (r: number, c: number) => {
    if (!isBusy || pe.stepIndex === null) return false;
    return isWs ? r === pe.stepIndex && c === pe.row : r === pe.row && c === pe.stepIndex;
  };
  const highlightW = (r: number, c: number) => {
    if (isWs) return r === pe.row && c === pe.col;
    if (!isBusy || pe.stepIndex === null) return false;
    return r === pe.stepIndex && c === pe.col;
  };
  const highlightC = (r: number, c: number) => {
    if (!isBusy || pe.stepIndex === null) return false;
    return isWs ? r === pe.stepIndex && c === pe.col : r === pe.row && c === pe.col;
  };

  return (
    <aside
      aria-label="PE 内部微架构解剖"
      className="flex flex-col gap-4 rounded-xl border border-white/[0.08] bg-[#10141b] p-4 shadow-[0_12px_36px_rgba(0,0,0,0.45)]"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
          <Cpu className="h-4 w-4 text-emerald-400" />
          <span className="font-mono">
            PE[{pe.row},{pe.col}] 内部微架构
          </span>
        </div>
        <span className={`rounded border px-2 py-0.5 font-mono text-[10px] ${badge.cls}`}>
          {badge.text}
        </span>
      </div>

      {/* Interactive SVG schematic of the PE internal MAC datapath */}
      <div className="rounded-lg border border-white/[0.06] bg-[#0a0e14] p-2.5">
        <svg
          viewBox="0 0 320 205"
          className="h-auto w-full select-none"
          role="img"
          aria-label={`PE[${pe.row},${pe.col}] 乘加器数据通路`}
        >
          {/* Outer PE Silicon Boundary */}
          <rect
            x="48"
            y="30"
            width="224"
            height="142"
            rx="10"
            fill="#0f151e"
            stroke={
              pe.status === 'active'
                ? '#34d399'
                : pe.status === 'zero-skip'
                  ? '#fbbf24'
                  : '#243041'
            }
            strokeWidth="1.5"
            strokeDasharray={pe.status === 'zero-skip' ? '5 3' : undefined}
          />

          {/* Left Activation Input Bus */}
          <line
            x1="8"
            y1="82"
            x2="96"
            y2="82"
            stroke={pe.leftIn !== null ? '#f5efa3' : '#334155'}
            strokeWidth="2"
          />
          <polygon
            points="96,78 104,82 96,86"
            fill={pe.leftIn !== null ? '#f5efa3' : '#334155'}
          />
          <text x="6" y="72" fill="#f5efa3" fontSize="10" fontFamily="monospace">
            {pe.leftLabel ?? 'A_in'}
          </text>
          <text x="10" y="98" fill="#fef08a" fontSize="12" fontWeight="700" fontFamily="monospace">
            {pe.leftIn !== null ? pe.leftIn : '—'}
          </text>

          {/* Right Forwarded Activation Bus */}
          <line
            x1="146"
            y1="82"
            x2="306"
            y2="82"
            stroke={pe.rightOut !== null ? '#f5efa3' : '#334155'}
            strokeWidth="1.5"
            strokeDasharray="4 3"
          />
          <polygon
            points="306,78 314,82 306,86"
            fill={pe.rightOut !== null ? '#f5efa3' : '#334155'}
          />
          <text x="278" y="72" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
            A_out
          </text>
          <text x="282" y="98" fill="#f5efa3" fontSize="11" fontFamily="monospace">
            {pe.rightOut !== null ? pe.rightOut : '—'}
          </text>

          {/* Top Input Bus (P_in in WS, W_in in OS) */}
          <line
            x1="210"
            y1="8"
            x2="210"
            y2={isWs ? '108' : '64'}
            stroke={pe.topIn !== null ? (isWs ? '#34d399' : '#38bdf8') : '#334155'}
            strokeWidth="2"
          />
          <polygon
            points={isWs ? '206,108 214,108 210,116' : '206,64 214,64 210,72'}
            fill={pe.topIn !== null ? (isWs ? '#34d399' : '#38bdf8') : '#334155'}
          />
          <text
            x="218"
            y="18"
            fill={isWs ? '#6ee7b7' : '#7dd3fc'}
            fontSize="10"
            fontFamily="monospace"
          >
            {isWs ? `P_in=${pe.topIn ?? '—'}` : `${pe.topLabel ?? 'W_in'}=${pe.topIn ?? '—'}`}
          </text>

          {/* Stationary Register Box */}
          <rect
            x="64"
            y="118"
            width="86"
            height="42"
            rx="6"
            fill="#141d2b"
            stroke={isWs ? '#38bdf8' : '#34d399'}
            strokeWidth="1.2"
          />
          <text x="107" y="133" textAnchor="middle" fill="#94a3b8" fontSize="9" fontFamily="monospace">
            {isWs ? '驻留权重 W' : '驻留累加 Acc'}
          </text>
          <text
            x="107"
            y="151"
            textAnchor="middle"
            fill={isWs ? '#7dd3fc' : '#6ee7b7'}
            fontSize="13"
            fontWeight="700"
            fontFamily="monospace"
          >
            {pe.stationary}
          </text>

          {/* Wire from Stationary W to Multiplier in WS mode */}
          {isWs ? (
            <line x1="125" y1="118" x2="125" y2="98" stroke="#38bdf8" strokeWidth="1.5" />
          ) : (
            <path
              d="M 210 72 L 152 72 L 142 78"
              fill="none"
              stroke={pe.topIn !== null ? '#38bdf8' : '#334155'}
              strokeWidth="1.5"
            />
          )}

          {/* Multiplier Circle (×) */}
          <circle
            cx="125"
            cy="82"
            r="17"
            fill={pe.status === 'active' ? '#0d2b22' : '#161e2b'}
            stroke={pe.status === 'active' ? '#4ade80' : pe.status === 'zero-skip' ? '#fbbf24' : '#475569'}
            strokeWidth="1.6"
          />
          <text
            x="125"
            y="87"
            textAnchor="middle"
            fill={pe.status === 'zero-skip' ? '#fcd34d' : '#e2e8f0'}
            fontSize="15"
            fontWeight="700"
            fontFamily="monospace"
          >
            ×
          </text>

          {/* Multiplier -> Adder wire */}
          <path
            d="M 142 88 L 166 132 L 192 132"
            fill="none"
            stroke={pe.product !== null ? '#4ade80' : '#334155'}
            strokeWidth="1.8"
          />
          {pe.product !== null && (
            <text x="166" y="122" textAnchor="middle" fill="#86efac" fontSize="10" fontFamily="monospace">
              {pe.status === 'zero-skip' ? '0(跳)' : pe.product}
            </text>
          )}

          {/* Adder Circle (+) */}
          <circle
            cx="210"
            cy="132"
            r="17"
            fill={pe.status === 'active' ? '#0d2b22' : '#161e2b'}
            stroke={pe.status === 'active' ? '#4ade80' : '#475569'}
            strokeWidth="1.6"
          />
          <text x="210" y="137" textAnchor="middle" fill="#e2e8f0" fontSize="15" fontWeight="700" fontFamily="monospace">
            +
          </text>

          {/* Feedback loop to Acc in OS mode */}
          {!isWs && (
            <path
              d="M 193 139 L 150 139"
              fill="none"
              stroke="#34d399"
              strokeWidth="1.4"
              strokeDasharray="3 2"
            />
          )}

          {/* Bottom Output Bus */}
          <line
            x1="210"
            y1="149"
            x2="210"
            y2="192"
            stroke={pe.bottomOut !== null ? (isWs ? '#34d399' : '#38bdf8') : '#334155'}
            strokeWidth="2"
          />
          <polygon
            points="206,192 214,192 210,200"
            fill={pe.bottomOut !== null ? (isWs ? '#34d399' : '#38bdf8') : '#334155'}
          />
          <text
            x="218"
            y="192"
            fill={isWs ? '#6ee7b7' : '#7dd3fc'}
            fontSize="10"
            fontFamily="monospace"
          >
            {isWs
              ? `P_out=${pe.bottomOut ?? '—'}`
              : `W_out=${pe.bottomOut ?? '—'}`}
          </text>
        </svg>

        <div className="mt-2 rounded-md border border-white/[0.05] bg-[#0e131b] px-2.5 py-2 font-mono text-[11px] text-slate-300">
          {isBusy && multLeft !== null && multRight !== null ? (
            pe.status === 'zero-skip' ? (
              <span className="text-amber-300">
                检测到零操作数 ({multLeft} × {multRight}) → 门控跳过乘加，保留 {addPrev ?? 0}
              </span>
            ) : (
              <span>
                <span className="text-amber-200">{multLeft}</span> ×{' '}
                <span className="text-sky-300">{multRight}</span> +{' '}
                <span className="text-slate-400">{addPrev ?? 0}</span> ={' '}
                <span className="font-bold text-emerald-300">
                  {isWs ? pe.bottomOut : pe.stationary}
                </span>
              </span>
            )
          ) : (
            <span className="text-slate-500">
              {pe.status === 'done'
                ? isWs
                  ? `该 PE 已完成全部 ${pe.executedSteps} 拍转发计算`
                  : `该 PE 已完成累加，驻留最终结果 C[${pe.row},${pe.col}] = ${pe.stationary}`
                : '数据波前尚未抵达该 PE，当前时钟周期空转'}
            </span>
          )}
        </div>
      </div>

      {/* Live A x W = C Matrix Reference */}
      <div className="grid grid-cols-3 gap-2">
        <MatrixGrid
          title="输入 A"
          accentClass="text-amber-200"
          values={matrixA}
          highlightPredicate={highlightA}
        />
        <MatrixGrid
          title="权重 W"
          accentClass="text-sky-300"
          values={matrixW}
          highlightPredicate={highlightW}
        />
        <MatrixGrid
          title="输出 C"
          accentClass="text-emerald-300"
          values={snapshot.outputMatrix}
          highlightPredicate={highlightC}
          justCompletedSet={justCompletedSet}
        />
      </div>
    </aside>
  );
}
