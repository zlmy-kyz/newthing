import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RotateCcw } from 'lucide-react';

const GRID_SIZE = 28;
const SPACING = 0.28;

export function WaveFieldExperiment() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [frequency, setFrequency] = useState(1.8);
  const [amplitude, setAmplitude] = useState(0.65);
  const [speed, setSpeed] = useState(1.2);
  const paramsRef = useRef({ frequency, amplitude, speed });

  useEffect(() => {
    paramsRef.current = { frequency, amplitude, speed };
  }, [frequency, amplitude, speed]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0d1118');

    const camera = new THREE.PerspectiveCamera(
      45,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.1,
      100,
    );
    camera.position.set(6.5, 5.2, 7.5);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;

    const totalPoints = GRID_SIZE * GRID_SIZE;
    const positions = new Float32Array(totalPoints * 3);
    const colors = new Float32Array(totalPoints * 3);
    const offset = ((GRID_SIZE - 1) * SPACING) / 2;

    for (let ix = 0; ix < GRID_SIZE; ix++) {
      for (let iz = 0; iz < GRID_SIZE; iz++) {
        const idx = (ix * GRID_SIZE + iz) * 3;
        positions[idx] = ix * SPACING - offset;
        positions[idx + 1] = 0;
        positions[idx + 2] = iz * SPACING - offset;
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const material = new THREE.PointsMaterial({
      size: 0.14,
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
    });
    const points = new THREE.Points(geometry, material);
    scene.add(points);

    const gridHelper = new THREE.GridHelper(GRID_SIZE * SPACING, 14, '#1f2937', '#141a24');
    gridHelper.position.y = -1.2;
    scene.add(gridHelper);

    const lowColor = new THREE.Color('#1d4ed8');
    const midColor = new THREE.Color('#10b981');
    const highColor = new THREE.Color('#6ee7b7');
    const tempColor = new THREE.Color();

    let animationFrameId = 0;
    let elapsed = 0;
    let lastTime = performance.now();

    const animate = (now: number) => {
      animationFrameId = requestAnimationFrame(animate);
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;

      const { frequency: freq, amplitude: amp, speed: spd } = paramsRef.current;
      elapsed += dt * spd;

      const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute;
      const colAttr = geometry.getAttribute('color') as THREE.BufferAttribute;

      for (let ix = 0; ix < GRID_SIZE; ix++) {
        for (let iz = 0; iz < GRID_SIZE; iz++) {
          const i = ix * GRID_SIZE + iz;
          const x = posAttr.getX(i);
          const z = posAttr.getZ(i);
          const r1 = Math.hypot(x - 1.2, z);
          const r2 = Math.hypot(x + 1.2, z);
          const wave = (Math.sin(r1 * freq - elapsed * 2.2) + Math.sin(r2 * freq - elapsed * 2.2)) * 0.5;
          const y = wave * amp;
          posAttr.setY(i, y);

          const norm = (wave + 1) * 0.5;
          if (norm < 0.5) {
            tempColor.lerpColors(lowColor, midColor, norm * 2);
          } else {
            tempColor.lerpColors(midColor, highColor, (norm - 0.5) * 2);
          }
          colAttr.setXYZ(i, tempColor.r, tempColor.g, tempColor.b);
        }
      }

      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
      controls.update();
      renderer.render(scene, camera);
    };

    animationFrameId = requestAnimationFrame(animate);

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth;
      const h = Math.max(container.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    return () => {
      cancelAnimationFrame(animationFrameId);
      resizeObserver.disconnect();
      controls.dispose();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_1fr]">
      <section className="flex flex-col gap-4 rounded-xl border border-slate-800 bg-[#111620] p-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-200">参数控制</h2>
          <button
            type="button"
            onClick={() => {
              setFrequency(1.8);
              setAmplitude(0.65);
              setSpeed(1.2);
            }}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2 py-1 text-xs text-slate-300 hover:border-emerald-500/60 hover:text-emerald-300"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            重置
          </button>
        </div>

        <label className="flex flex-col gap-1.5 text-xs text-slate-400">
          <span className="flex justify-between">
            <span>波数 / 频率</span>
            <span className="font-mono text-emerald-400">{frequency.toFixed(1)}</span>
          </span>
          <input
            type="range"
            min={0.6}
            max={4.0}
            step={0.1}
            value={frequency}
            onChange={(e) => setFrequency(Number(e.target.value))}
            className="accent-emerald-400"
          />
        </label>

        <label className="flex flex-col gap-1.5 text-xs text-slate-400">
          <span className="flex justify-between">
            <span>振幅</span>
            <span className="font-mono text-emerald-400">{amplitude.toFixed(2)}</span>
          </span>
          <input
            type="range"
            min={0.1}
            max={1.4}
            step={0.05}
            value={amplitude}
            onChange={(e) => setAmplitude(Number(e.target.value))}
            className="accent-emerald-400"
          />
        </label>

        <label className="flex flex-col gap-1.5 text-xs text-slate-400">
          <span className="flex justify-between">
            <span>传播速度</span>
            <span className="font-mono text-emerald-400">{speed.toFixed(1)}×</span>
          </span>
          <input
            type="range"
            min={0}
            max={3.0}
            step={0.1}
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
            className="accent-emerald-400"
          />
        </label>

        <p className="mt-auto rounded-lg border border-slate-800/80 bg-[#0b0e14] p-3 text-xs leading-relaxed text-slate-400">
          此模板用于验证 <code className="text-emerald-400">Three.js + WebGL + OrbitControls</code>{' '}
          交互管线。拖动可旋转视角，滚轮可缩放。
        </p>
      </section>

      <section className="flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-[#111620]">
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2.5 text-xs text-slate-400">
          <span className="font-medium text-slate-200">三维波动干涉场（Three.js 示例模板）</span>
          <span>拖动旋转 · 滚轮缩放</span>
        </div>
        <div ref={mountRef} className="h-[460px] w-full" />
      </section>
    </div>
  );
}
