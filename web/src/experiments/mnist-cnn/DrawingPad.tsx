import { useCallback, useEffect, useRef, useState } from 'react';
import { Pencil, Trash2, Undo2 } from 'lucide-react';
import type { MnistSample } from './cnnEngine';
import { preprocessCanvasTo28x28, samplePixelsToFloat32 } from './preprocess';

interface DrawingPadProps {
  samples: MnistSample[];
  activeSampleDigit: number | null;
  onInputChange: (pixels28x28: Float32Array, activeSample: number | null) => void;
}

const CANVAS_SIZE = 280;
const STROKE_COLOR = '#f5efa3';

export function DrawingPad({
  samples,
  activeSampleDigit,
  onInputChange,
}: DrawingPadProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isDrawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const historyRef = useRef<ImageData[]>([]);
  const rafInferRef = useRef<number | null>(null);
  const [canUndo, setCanUndo] = useState(false);

  const emitCanvasInference = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { pixels, hasInk } = preprocessCanvasTo28x28(canvas);
    onInputChange(hasInk ? pixels : new Float32Array(784), null);
  }, [onInputChange]);

  const scheduleInference = useCallback(() => {
    if (rafInferRef.current !== null) return;
    rafInferRef.current = requestAnimationFrame(() => {
      rafInferRef.current = null;
      emitCanvasInference();
    });
  }, [emitCanvasInference]);

  useEffect(() => {
    return () => {
      if (rafInferRef.current !== null) {
        cancelAnimationFrame(rafInferRef.current);
      }
    };
  }, []);

  const pushSnapshot = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d', { willReadFrequently: true });
    if (!canvas || !ctx) return;
    const snap = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    historyRef.current = [...historyRef.current.slice(-19), snap];
    setCanUndo(true);
  }, []);

  const drawSampleToCanvas = useCallback((sample: MnistSample) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d', { willReadFrequently: true });
    if (!canvas || !ctx) return;

    const small = document.createElement('canvas');
    small.width = 28;
    small.height = 28;
    const sCtx = small.getContext('2d');
    if (!sCtx) return;

    const imgData = sCtx.createImageData(28, 28);
    // Warm cream ink color matching the reference aesthetic (#f5efa3)
    for (let i = 0; i < 784; i++) {
      const v = sample.pixels[i] ?? 0;
      const idx = i * 4;
      imgData.data[idx] = 245;
      imgData.data[idx + 1] = 239;
      imgData.data[idx + 2] = 163;
      imgData.data[idx + 3] = v;
    }
    sCtx.putImageData(imgData, 0, 0);

    ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(small, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
    ctx.restore();
  }, []);

  // Load initial sample "2" once samples arrive
  const initializedRef = useRef(false);
  useEffect(() => {
    if (initializedRef.current || samples.length === 0) return;
    initializedRef.current = true;
    const initial = samples.find((s) => s.digit === 2) ?? samples[0];
    if (initial) {
      drawSampleToCanvas(initial);
      onInputChange(samplePixelsToFloat32(initial.pixels), initial.digit);
    }
  }, [samples, drawSampleToCanvas, onInputChange]);

  const getLocalPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * CANVAS_SIZE,
      y: ((e.clientY - rect.top) / rect.height) * CANVAS_SIZE,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d', { willReadFrequently: true });
    if (!canvas || !ctx) return;

    canvas.setPointerCapture(e.pointerId);
    pushSnapshot();

    const pt = getLocalPoint(e);
    isDrawingRef.current = true;
    lastPointRef.current = pt;

    ctx.save();
    ctx.fillStyle = STROKE_COLOR;
    ctx.shadowColor = 'rgba(245, 239, 163, 0.35)';
    ctx.shadowBlur = 4;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 10.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    scheduleInference();
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || !lastPointRef.current) return;
    e.preventDefault();
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d', { willReadFrequently: true });
    if (!canvas || !ctx) return;

    const pt = getLocalPoint(e);
    const prev = lastPointRef.current;

    ctx.save();
    ctx.strokeStyle = STROKE_COLOR;
    ctx.lineWidth = 21;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowColor = 'rgba(245, 239, 163, 0.32)';
    ctx.shadowBlur = 4;
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    ctx.restore();

    lastPointRef.current = pt;
    scheduleInference();
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    lastPointRef.current = null;
    if (canvasRef.current?.hasPointerCapture(e.pointerId)) {
      canvasRef.current.releasePointerCapture(e.pointerId);
    }
    emitCanvasInference();
  };

  const handleUndo = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d', { willReadFrequently: true });
    if (!canvas || !ctx || historyRef.current.length === 0) return;
    const prev = historyRef.current.pop()!;
    ctx.putImageData(prev, 0, 0);
    setCanUndo(historyRef.current.length > 0);
    emitCanvasInference();
  };

  const handleClear = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d', { willReadFrequently: true });
    if (!canvas || !ctx) return;
    pushSnapshot();
    ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    onInputChange(new Float32Array(784), null);
  };

  const handleSelectSample = (sample: MnistSample) => {
    pushSnapshot();
    drawSampleToCanvas(sample);
    onInputChange(samplePixelsToFloat32(sample.pixels), sample.digit);
  };

  return (
    <section
      aria-label="手写输入"
      className="flex flex-col rounded-xl border border-white/[0.08] bg-[#10141b] p-4 shadow-[0_12px_36px_rgba(0,0,0,0.45)]"
    >
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
          <Pencil className="h-4 w-4 text-emerald-400" />
          <span>手写输入</span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            id="mnist-undo-btn"
            type="button"
            onClick={handleUndo}
            disabled={!canUndo}
            title="撤销上一笔"
            className="inline-flex items-center justify-center rounded-md border border-transparent p-1.5 text-slate-400 transition hover:border-white/10 hover:bg-white/[0.04] hover:text-slate-200 disabled:cursor-not-allowed disabled:opacity-35"
          >
            <Undo2 className="h-3.5 w-3.5" />
          </button>
          <button
            id="mnist-clear-btn"
            type="button"
            onClick={handleClear}
            className="inline-flex items-center gap-1 rounded-md border border-transparent px-2 py-1 text-xs text-slate-400 transition hover:border-white/10 hover:bg-white/[0.04] hover:text-slate-200"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>清空</span>
          </button>
        </div>
      </div>

      <div
        className="relative aspect-square w-full overflow-hidden rounded-lg border border-white/[0.07] bg-[#090c10]"
        style={{
          backgroundImage:
            'radial-gradient(rgba(148, 163, 184, 0.22) 1px, transparent 1px)',
          backgroundSize: '14px 14px',
          backgroundPosition: '7px 7px',
        }}
      >
        <canvas
          id="mnist-draw-canvas"
          ref={canvasRef}
          width={CANVAS_SIZE}
          height={CANVAS_SIZE}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="h-full w-full cursor-crosshair touch-none"
        />
      </div>

      <div className="mt-4">
        <div className="mb-2 flex items-center justify-between text-xs">
          <span className="text-slate-400">示例数字</span>
          <span className="text-slate-500">点击试一试</span>
        </div>

        <div className="grid grid-cols-10 gap-1">
          {Array.from({ length: 10 }, (_, digit) => {
            const sample = samples.find((s) => s.digit === digit);
            const isActive = activeSampleDigit === digit;
            return (
              <button
                key={digit}
                id={`mnist-sample-${digit}`}
                type="button"
                disabled={!sample}
                onClick={() => sample && handleSelectSample(sample)}
                className={`flex h-8 items-center justify-center rounded-md border font-mono text-xs font-medium transition ${
                  isActive
                    ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-300'
                    : 'border-white/[0.07] bg-[#161b24] text-slate-300 hover:border-white/20 hover:bg-[#1d2430] hover:text-white'
                } disabled:opacity-40`}
              >
                {digit}
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
