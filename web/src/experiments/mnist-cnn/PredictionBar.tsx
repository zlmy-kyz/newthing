import type { MnistInferenceResult } from './cnnEngine';

interface PredictionBarProps {
  result: MnistInferenceResult;
}

export function PredictionBar({ result }: PredictionBarProps) {
  const hasPrediction = result.hasInput && result.predictedDigit >= 0;

  return (
    <section
      aria-label="识别结果与类别概率"
      className="grid gap-5 rounded-xl border border-white/[0.08] bg-[#10141b] px-5 py-4 shadow-[0_12px_36px_rgba(0,0,0,0.45)] md:grid-cols-[200px_1fr] md:items-center"
    >
      <div className="flex flex-col justify-center border-b border-white/[0.06] pb-4 md:border-b-0 md:border-r md:pb-0 md:pr-5">
        <span className="text-xs font-medium text-slate-400">识别结果</span>
        <div className="mt-2 flex items-baseline gap-4">
          <span
            id="mnist-predicted-digit"
            className={`font-mono text-5xl font-bold leading-none tabular-nums tracking-tight ${
              hasPrediction ? 'text-emerald-400' : 'text-slate-600'
            }`}
          >
            {hasPrediction ? result.predictedDigit : '—'}
          </span>
          <div className="flex flex-col">
            <span className="text-[11px] text-slate-500">置信度</span>
            <span
              id="mnist-confidence"
              className="font-mono text-lg font-semibold tabular-nums text-slate-100"
            >
              {hasPrediction ? `${(result.confidence * 100).toFixed(2)}%` : '0.00%'}
            </span>
          </div>
        </div>
      </div>

      <div className="flex flex-col">
        <div className="mb-2.5 flex items-center justify-between text-xs">
          <span className="font-medium text-slate-300">类别概率</span>
          <span className="font-mono text-[11px] text-slate-500">Softmax</span>
        </div>

        <div className="grid grid-cols-5 gap-2 sm:grid-cols-10">
          {Array.from({ length: 10 }, (_, digit) => {
            const prob = hasPrediction ? result.probabilities[digit] : 0;
            const pct = prob * 100;
            const isWinner = hasPrediction && digit === result.predictedDigit;

            return (
              <div key={digit} className="flex flex-col items-center gap-1.5">
                <span
                  className={`font-mono text-[11px] tabular-nums ${
                    isWinner ? 'font-semibold text-emerald-300' : 'text-slate-500'
                  }`}
                >
                  {pct.toFixed(1)}%
                </span>

                <div className="relative flex h-11 w-full items-end overflow-hidden rounded-md border border-white/[0.06] bg-[#1a2029]">
                  <div
                    className={`w-full transition-all duration-200 ease-out ${
                      isWinner
                        ? 'bg-gradient-to-t from-emerald-500 to-emerald-300 shadow-[0_0_16px_rgba(74,222,128,0.45)]'
                        : 'bg-emerald-500/45'
                    }`}
                    style={{
                      height: `${Math.max(pct, prob > 0.002 ? 4 : 0)}%`,
                    }}
                  />
                </div>

                <span
                  className={`font-mono text-xs ${
                    isWinner ? 'font-semibold text-emerald-300' : 'text-slate-500'
                  }`}
                >
                  {digit}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
