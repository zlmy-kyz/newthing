import { useCallback, useEffect, useState } from 'react';
import {
  createEmptyInferenceResult,
  loadMnistCnnBundle,
  runMnistCnnInference,
  type MnistCnnWeights,
  type MnistInferenceResult,
  type MnistSample,
} from './cnnEngine';
import { DrawingPad } from './DrawingPad';
import { Network3DScene } from './Network3DScene';
import { PredictionBar } from './PredictionBar';

export function MnistCnnExperiment() {
  const [weights, setWeights] = useState<MnistCnnWeights | null>(null);
  const [samples, setSamples] = useState<MnistSample[]>([]);
  const [result, setResult] = useState<MnistInferenceResult>(() => createEmptyInferenceResult());
  const [activeSampleDigit, setActiveSampleDigit] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadMnistCnnBundle()
      .then((bundle) => {
        if (cancelled) return;
        setWeights(bundle.weights);
        setSamples(bundle.samples);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : '加载模型权重失败');
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const handleInputChange = useCallback(
    (pixels28x28: Float32Array, sampleDigit: number | null) => {
      setActiveSampleDigit(sampleDigit);
      if (!weights) return;
      const nextResult = runMnistCnnInference(weights, pixels28x28);
      setResult(nextResult);
    },
    [weights],
  );

  if (error) {
    return (
      <div className="rounded-xl border border-red-500/30 bg-red-950/20 p-6 text-sm text-red-300">
        无法加载 MNIST CNN 模型资源：{error}
      </div>
    );
  }

  if (!weights) {
    return (
      <div className="flex h-[520px] items-center justify-center rounded-xl border border-white/[0.08] bg-[#10141b] text-sm text-slate-400">
        正在加载 14,538 参数 CNN 权重...
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2 px-0.5">
        <div className="flex items-center gap-2.5">
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">手写数字识别</h2>
          <span className="rounded border border-emerald-500/30 bg-emerald-500/12 px-2 py-0.5 font-mono text-xs font-medium text-emerald-400">
            CNN
          </span>
        </div>

        <div className="flex items-center gap-3 font-mono text-xs text-slate-400">
          <span>MNIST / 28 × 28 / 10 类</span>
          <span className="hidden text-slate-600 sm:inline">·</span>
          <span className="hidden text-emerald-400/90 sm:inline">
            测试准确率 {(weights.testAccuracy * 100).toFixed(2)}%
          </span>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-[310px_1fr] lg:items-stretch">
        <DrawingPad
          samples={samples}
          activeSampleDigit={activeSampleDigit}
          onInputChange={handleInputChange}
        />
        <Network3DScene weights={weights} result={result} />
      </div>

      <PredictionBar result={result} />

      <footer className="flex items-center justify-between px-1 font-mono text-[11px] text-slate-500">
        <span>卷积神经网络 · {weights.totalParams.toLocaleString()} 个参数</span>
        <span id="mnist-inference-time">
          推理耗时 {result.hasInput ? `${result.inferenceMs.toFixed(2)} ms` : '—'}
        </span>
      </footer>
    </div>
  );
}
