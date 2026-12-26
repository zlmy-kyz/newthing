import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Box, Maximize2, Minimize2, RotateCcw } from 'lucide-react';
import type { MnistCnnWeights, MnistInferenceResult } from './cnnEngine';

interface Network3DSceneProps {
  weights: MnistCnnWeights;
  result: MnistInferenceResult;
}

type LayerKind = 'input' | 'conv1' | 'pool1' | 'conv2' | 'pool2' | 'fc1' | 'output';

interface HoverInfo {
  kind: LayerKind;
  title: string;
  subtitle: string;
  channelIndex: number;
  width?: number;
  height?: number;
  values?: Float32Array;
  maxValue?: number;
  meanValue?: number;
  scalarValue?: number;
  probability?: number;
}

interface LayerSpec {
  id: LayerKind;
  title: string;
  dims: string;
  anchorX: number;
}

const LAYER_SPECS: LayerSpec[] = [
  { id: 'input', title: '输入层', dims: '28×28×1', anchorX: -9.1 },
  { id: 'conv1', title: '卷积 1', dims: '24×24×8', anchorX: -6.1 },
  { id: 'pool1', title: '池化 1', dims: '12×12×8', anchorX: -3.1 },
  { id: 'conv2', title: '卷积 2', dims: '10×10×16', anchorX: -0.1 },
  { id: 'pool2', title: '池化 2', dims: '5×5×16', anchorX: 2.75 },
  { id: 'fc1', title: '全连接', dims: '32', anchorX: 5.55 },
  { id: 'output', title: '输出层', dims: '10', anchorX: 8.3 },
];

const PLANE_Y_ROT = 1.08;
const MAX_LINE_SEGMENTS = 700;

interface SliceMeshRef {
  kind: 'input' | 'conv1' | 'pool1' | 'conv2' | 'pool2';
  channel: number;
  width: number;
  height: number;
  mesh: THREE.Mesh;
  border: THREE.LineSegments;
  baseBorderColor: THREE.Color;
  texture: THREE.DataTexture;
  texPixels: Uint8Array;
  texWidth: number;
  texHeight: number;
  cellPx: number;
  position: THREE.Vector3;
  planeSize: number;
}

function colorForActivation(
  kind: SliceMeshRef['kind'],
  norm: number,
  outRgb: [number, number, number],
): number {
  const t = Math.max(0, Math.min(1, norm));
  const boosted = Math.pow(t, 0.78);

  if (kind === 'input') {
    outRgb[0] = Math.round(12 + boosted * 138);
    outRgb[1] = Math.round(22 + boosted * 228);
    outRgb[2] = Math.round(18 + boosted * 145);
    return Math.round(90 + boosted * 165);
  }
  if (kind === 'conv1') {
    outRgb[0] = Math.round(12 + boosted * 102);
    outRgb[1] = Math.round(22 + boosted * 218);
    outRgb[2] = Math.round(20 + boosted * 146);
    return Math.round(24 + boosted * 226);
  }
  if (kind === 'pool1') {
    outRgb[0] = Math.round(12 + boosted * 86);
    outRgb[1] = Math.round(24 + boosted * 204);
    outRgb[2] = Math.round(26 + boosted * 176);
    return Math.round(24 + boosted * 226);
  }
  if (kind === 'conv2') {
    outRgb[0] = Math.round(16 + boosted * 105);
    outRgb[1] = Math.round(24 + boosted * 176);
    outRgb[2] = Math.round(38 + boosted * 205);
    return Math.round(16 + boosted * 234);
  }
  // pool2
  outRgb[0] = Math.round(26 + boosted * 148);
  outRgb[1] = Math.round(24 + boosted * 132);
  outRgb[2] = Math.round(46 + boosted * 202);
  return Math.round(18 + boosted * 232);
}

function updateFeatureTexture(
  slice: SliceMeshRef,
  data: Float32Array,
  offset: number,
  scaleMax: number,
) {
  const { width, height, texPixels, texWidth, cellPx, kind } = slice;
  const rgb: [number, number, number] = [0, 0, 0];
  const invMax = scaleMax > 1e-6 ? 1 / scaleMax : 0;

  // Keep inactive grid background highly translucent so stacked feature slices stay crisp and airy
  const bgAlpha =
    kind === 'input' ? 110 : kind === 'conv1' || kind === 'pool1' ? 28 : 18;
  for (let i = 0; i < texPixels.length; i += 4) {
    texPixels[i] = 10;
    texPixels[i + 1] = 15;
    texPixels[i + 2] = 20;
    texPixels[i + 3] = bgAlpha;
  }

  const gap = cellPx >= 4 ? 1 : 0;
  const fillPx = cellPx - gap;

  for (let y = 0; y < height; y++) {
    // Invert Y because Three.js DataTexture default flipY is false (row 0 = bottom)
    const dstCellY = height - 1 - y;
    const srcRow = offset + y * width;

    for (let x = 0; x < width; x++) {
      const val = data[srcRow + x];
      const norm = val * invMax;
      const alpha = colorForActivation(kind, norm, rgb);

      const baseX = x * cellPx;
      const baseY = dstCellY * cellPx;
      for (let py = 0; py < fillPx; py++) {
        const rowOffset = ((baseY + py) * texWidth + baseX) * 4;
        for (let px = 0; px < fillPx; px++) {
          const idx = rowOffset + px * 4;
          texPixels[idx] = rgb[0];
          texPixels[idx + 1] = rgb[1];
          texPixels[idx + 2] = rgb[2];
          texPixels[idx + 3] = alpha;
        }
      }
    }
  }

  slice.texture.needsUpdate = true;
}

function createDigitSprite(text: string): {
  sprite: THREE.Sprite;
  canvas: HTMLCanvasElement;
  texture: THREE.CanvasTexture;
  draw: (highlight: boolean) => void;
} {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;

  const draw = (highlight: boolean) => {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, 64, 64);
    ctx.font = highlight ? '700 38px ui-monospace, monospace' : '500 32px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = highlight ? '#86efac' : '#64748b';
    ctx.fillText(text, 32, 34);
    texture.needsUpdate = true;
  };

  draw(false);

  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(0.48, 0.48, 1);
  return { sprite, canvas, texture, draw };
}

function createHaloSprite(): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(64, 64, 4, 64, 64, 62);
  grad.addColorStop(0, 'rgba(134, 239, 172, 0.95)');
  grad.addColorStop(0.28, 'rgba(52, 211, 153, 0.55)');
  grad.addColorStop(0.65, 'rgba(16, 185, 129, 0.14)');
  grad.addColorStop(1, 'rgba(16, 185, 129, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);

  const texture = new THREE.CanvasTexture(canvas);
  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(1.25, 1.25, 1);
  sprite.visible = false;
  return sprite;
}

function FeaturePreviewCanvas({ info }: { info: HoverInfo }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !info.values || !info.width || !info.height) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = info.width;
    const h = info.height;
    const cell = Math.max(2, Math.floor(84 / Math.max(w, h)));
    canvas.width = w * cell;
    canvas.height = h * cell;

    ctx.fillStyle = '#090c10';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const maxVal = info.maxValue && info.maxValue > 1e-6 ? info.maxValue : 1;
    const rgb: [number, number, number] = [0, 0, 0];
    const sliceKind = info.kind === 'fc1' || info.kind === 'output' ? 'input' : info.kind;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = info.values[y * w + x] / maxVal;
        colorForActivation(sliceKind, v, rgb);
        ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
        ctx.fillRect(x * cell, y * cell, cell, cell);
      }
    }
  }, [info]);

  if (!info.values || !info.width || !info.height) return null;

  return (
    <canvas
      ref={canvasRef}
      className="h-20 w-20 rounded border border-white/10 bg-[#090c10]"
      style={{ imageRendering: 'pixelated' }}
    />
  );
}

export function Network3DScene({ weights, result }: Network3DSceneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const labelRefs = useRef<(HTMLDivElement | null)[]>([]);
  const [showConnections, setShowConnections] = useState(true);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [hoverInfo, setHoverInfo] = useState<HoverInfo | null>(null);

  const showConnectionsRef = useRef(showConnections);
  const resultRef = useRef(result);
  const weightsRef = useRef(weights);
  const resetCameraFnRef = useRef<(() => void) | null>(null);
  const syncSceneFnRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    showConnectionsRef.current = showConnections;
    syncSceneFnRef.current?.();
  }, [showConnections]);

  useEffect(() => {
    resultRef.current = result;
    weightsRef.current = weights;
    syncSceneFnRef.current?.();
  }, [result, weights]);

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  useEffect(() => {
    const mount = viewportRef.current;
    if (!mount) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0c1016');

    const camera = new THREE.PerspectiveCamera(
      38,
      mount.clientWidth / Math.max(mount.clientHeight, 1),
      0.1,
      100,
    );

    const setDefaultCamera = () => {
      const aspect = mount.clientWidth / Math.max(mount.clientHeight, 1);
      const zDist = Math.max(16.6, 25.2 / Math.max(aspect, 0.95));
      camera.position.set(-0.25, 1.85, zDist);
      controls.target.set(-0.25, -0.25, 0);
      controls.update();
    };

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(mount.clientWidth, mount.clientHeight);
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 6;
    controls.maxDistance = 34;
    controls.maxPolarAngle = Math.PI * 0.78;
    setDefaultCamera();
    resetCameraFnRef.current = setDefaultCamera;

    // Subtle ground grid beneath the 3D layers
    const floorGrid = new THREE.GridHelper(28, 28, '#1a2330', '#121822');
    floorGrid.position.set(0, -2.5, 0);
    scene.add(floorGrid);

    // Subtle lighting for 3D neuron spheres
    const ambient = new THREE.AmbientLight('#cbd5e1', 0.95);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight('#ffffff', 0.85);
    keyLight.position.set(4, 8, 10);
    scene.add(keyLight);

    // Interactive pickable meshes + feature slice registry
    const slices: SliceMeshRef[] = [];
    const pickables: THREE.Object3D[] = [];
    const disposables: { dispose: () => void }[] = [];

    const addFeatureStack = (
      kind: SliceMeshRef['kind'],
      channels: number,
      mapW: number,
      mapH: number,
      centerX: number,
      spacingX: number,
      planeSize: number,
      borderHex: string,
      cellPx: number,
    ) => {
      const planeGeom = new THREE.PlaneGeometry(planeSize, planeSize);
      const edgesGeom = new THREE.EdgesGeometry(planeGeom);
      disposables.push(planeGeom, edgesGeom);

      const startX = centerX - ((channels - 1) * spacingX) / 2;

      for (let c = 0; c < channels; c++) {
        const texWidth = mapW * cellPx;
        const texHeight = mapH * cellPx;
        const texPixels = new Uint8Array(texWidth * texHeight * 4);
        const texture = new THREE.DataTexture(texPixels, texWidth, texHeight, THREE.RGBAFormat);
        texture.magFilter = THREE.NearestFilter;
        texture.minFilter = THREE.NearestFilter;
        texture.needsUpdate = true;
        disposables.push(texture);

        const mat = new THREE.MeshBasicMaterial({
          map: texture,
          transparent: true,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        disposables.push(mat);

        const mesh = new THREE.Mesh(planeGeom, mat);
        const xPos = startX + c * spacingX;
        mesh.position.set(xPos, 0.25, 0);
        mesh.rotation.y = PLANE_Y_ROT;
        mesh.renderOrder = 10 + c;
        mesh.userData = { kind, channel: c };

        const baseBorderColor = new THREE.Color(borderHex);
        const borderMat = new THREE.LineBasicMaterial({
          color: baseBorderColor.clone(),
          transparent: true,
          opacity: kind === 'input' ? 0.9 : 0.34,
        });
        disposables.push(borderMat);

        const border = new THREE.LineSegments(edgesGeom, borderMat);
        mesh.add(border);

        scene.add(mesh);
        pickables.push(mesh);

        slices.push({
          kind,
          channel: c,
          width: mapW,
          height: mapH,
          mesh,
          border,
          baseBorderColor,
          texture,
          texPixels,
          texWidth,
          texHeight,
          cellPx,
          position: mesh.position.clone(),
          planeSize,
        });
      }
    };

    addFeatureStack('input', 1, 28, 28, -9.1, 0, 3.1, '#4ade80', 4);
    addFeatureStack('conv1', 8, 24, 24, -6.1, 0.19, 2.7, '#34d399', 2);
    addFeatureStack('pool1', 8, 12, 12, -3.1, 0.16, 2.25, '#2dd4bf', 4);
    addFeatureStack('conv2', 16, 10, 10, -0.1, 0.088, 1.9, '#60a5fa', 4);
    addFeatureStack('pool2', 16, 5, 5, 2.75, 0.072, 1.5, '#818cf8', 6);

    // FC1 (32 neurons arranged in 2 depth-staggered columns of 16)
    const fcSphereGeom = new THREE.SphereGeometry(0.085, 14, 14);
    disposables.push(fcSphereGeom);
    const fcMeshes: THREE.Mesh[] = [];
    const fcPositions: THREE.Vector3[] = [];

    for (let j = 0; j < 32; j++) {
      const col = j < 16 ? 0 : 1;
      const row = j % 16;
      const x = 5.15 + col * 0.8;
      const y = 2.08 - (row / 15) * 3.72;
      const z = col === 0 ? 0.46 : -0.46;

      const mat = new THREE.MeshStandardMaterial({
        color: '#2c3648',
        emissive: '#1e293b',
        emissiveIntensity: 0.4,
        roughness: 0.35,
        metalness: 0.15,
      });
      disposables.push(mat);

      const sphere = new THREE.Mesh(fcSphereGeom, mat);
      sphere.position.set(x, y, z);
      sphere.userData = { kind: 'fc1' as LayerKind, channel: j };
      scene.add(sphere);
      pickables.push(sphere);
      fcMeshes.push(sphere);
      fcPositions.push(sphere.position.clone());
    }

    // Output layer (10 neurons + digit labels + winner glow halo)
    const outSphereGeom = new THREE.SphereGeometry(0.11, 18, 18);
    disposables.push(outSphereGeom);
    const outMeshes: THREE.Mesh[] = [];
    const outPositions: THREE.Vector3[] = [];
    const outLabels: ReturnType<typeof createDigitSprite>[] = [];

    for (let o = 0; o < 10; o++) {
      const y = 1.98 - (o / 9) * 3.52;
      const pos = new THREE.Vector3(8.2, y, 0);

      const mat = new THREE.MeshStandardMaterial({
        color: '#232c38',
        emissive: '#111827',
        emissiveIntensity: 0.3,
        roughness: 0.3,
        metalness: 0.1,
      });
      disposables.push(mat);

      const sphere = new THREE.Mesh(outSphereGeom, mat);
      sphere.position.copy(pos);
      sphere.userData = { kind: 'output' as LayerKind, channel: o };
      scene.add(sphere);
      pickables.push(sphere);
      outMeshes.push(sphere);
      outPositions.push(pos);

      const digitSprite = createDigitSprite(String(o));
      digitSprite.sprite.position.set(pos.x + 0.48, pos.y, 0);
      scene.add(digitSprite.sprite);
      disposables.push(digitSprite.texture, digitSprite.sprite.material as THREE.Material);
      outLabels.push(digitSprite);
    }

    const winnerHalo = createHaloSprite();
    scene.add(winnerHalo);
    disposables.push(winnerHalo.material as THREE.Material);

    // Dynamic Connection Lines (single LineSegments buffer for ultra-fast updates)
    const linePosArray = new Float32Array(MAX_LINE_SEGMENTS * 2 * 3);
    const lineColArray = new Float32Array(MAX_LINE_SEGMENTS * 2 * 3);
    const lineGeom = new THREE.BufferGeometry();
    lineGeom.setAttribute('position', new THREE.BufferAttribute(linePosArray, 3));
    lineGeom.setAttribute('color', new THREE.BufferAttribute(lineColArray, 3));
    lineGeom.setDrawRange(0, 0);
    disposables.push(lineGeom);

    const lineMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    disposables.push(lineMat);

    const connectionLines = new THREE.LineSegments(lineGeom, lineMat);
    connectionLines.renderOrder = 2;
    scene.add(connectionLines);

    // Pre-bucket slice references by layer for fast updates
    const inputSlice = slices.find((s) => s.kind === 'input')!;
    const conv1Slices = slices.filter((s) => s.kind === 'conv1');
    const pool1Slices = slices.filter((s) => s.kind === 'pool1');
    const conv2Slices = slices.filter((s) => s.kind === 'conv2');
    const pool2Slices = slices.filter((s) => s.kind === 'pool2');

    // Precompute Conv2 kernel L1 strengths [oc * 8 + ic] for meaningful Pool1->Conv2 connections
    const conv2KernelStrength = new Float32Array(16 * 8);
    const computeKernelStrengths = () => {
      const w = weightsRef.current.conv2Weight;
      for (let oc = 0; oc < 16; oc++) {
        for (let ic = 0; ic < 8; ic++) {
          let sum = 0;
          const base = (oc * 8 + ic) * 9;
          for (let k = 0; k < 9; k++) sum += Math.abs(w[base + k]);
          conv2KernelStrength[oc * 8 + ic] = sum;
        }
      }
    };
    computeKernelStrengths();

    let hoveredObject: THREE.Object3D | null = null;

    const syncSceneData = () => {
      const res = resultRef.current;

      // 1. Update feature map textures
      updateFeatureTexture(inputSlice, res.input, 0, 1);
      for (let c = 0; c < 8; c++) {
        updateFeatureTexture(conv1Slices[c], res.conv1, c * 576, res.conv1Max);
        updateFeatureTexture(pool1Slices[c], res.pool1, c * 144, res.pool1Max);
      }
      for (let c = 0; c < 16; c++) {
        updateFeatureTexture(conv2Slices[c], res.conv2, c * 100, res.conv2Max);
        updateFeatureTexture(pool2Slices[c], res.pool2, c * 25, res.pool2Max);
      }

      // 2. Update FC1 spheres
      const fcInv = res.fc1Max > 1e-6 ? 1 / res.fc1Max : 0;
      for (let j = 0; j < 32; j++) {
        const act = res.hasInput ? res.fc1[j] * fcInv : 0;
        const mat = fcMeshes[j].material as THREE.MeshStandardMaterial;
        const scale = 0.85 + act * 0.55;
        fcMeshes[j].scale.setScalar(scale);

        if (act > 0.08) {
          mat.color.setRGB(0.28 + act * 0.55, 0.35 + act * 0.45, 0.52 + act * 0.36);
          mat.emissive.setRGB(0.18 + act * 0.58, 0.2 + act * 0.36, 0.35 + act * 0.46);
          mat.emissiveIntensity = 0.35 + act * 1.1;
        } else {
          mat.color.set('#283140');
          mat.emissive.set('#141923');
          mat.emissiveIntensity = 0.25;
        }
      }

      // 3. Update Output spheres & winner halo
      let hasWinner = res.hasInput && res.predictedDigit >= 0;
      for (let o = 0; o < 10; o++) {
        const prob = res.hasInput ? res.probabilities[o] : 0;
        const isWinner = hasWinner && o === res.predictedDigit;
        const mat = outMeshes[o].material as THREE.MeshStandardMaterial;

        if (isWinner) {
          outMeshes[o].scale.setScalar(1.42);
          mat.color.set('#a7f3d0');
          mat.emissive.set('#4ade80');
          mat.emissiveIntensity = 1.65;
          winnerHalo.position.copy(outPositions[o]);
          winnerHalo.visible = true;
        } else if (prob > 0.03) {
          outMeshes[o].scale.setScalar(0.95 + prob * 0.35);
          mat.color.setRGB(0.22 + prob * 0.3, 0.36 + prob * 0.45, 0.3 + prob * 0.3);
          mat.emissive.set('#10b981');
          mat.emissiveIntensity = prob * 0.85;
        } else {
          outMeshes[o].scale.setScalar(0.9);
          mat.color.set('#222a36');
          mat.emissive.set('#0f141c');
          mat.emissiveIntensity = 0.2;
        }
        outLabels[o].draw(isWinner);
      }
      if (!hasWinner) {
        winnerHalo.visible = false;
      }

      // 4. Rebuild Connection Lines
      connectionLines.visible = showConnectionsRef.current && res.hasInput;
      if (!connectionLines.visible) {
        lineGeom.setDrawRange(0, 0);
        return;
      }

      let segCount = 0;
      const pushSegment = (
        x1: number,
        y1: number,
        z1: number,
        x2: number,
        y2: number,
        z2: number,
        r: number,
        g: number,
        b: number,
        fadeTo = 0.72,
      ) => {
        if (segCount >= MAX_LINE_SEGMENTS) return;
        const pIdx = segCount * 6;
        linePosArray[pIdx] = x1;
        linePosArray[pIdx + 1] = y1;
        linePosArray[pIdx + 2] = z1;
        linePosArray[pIdx + 3] = x2;
        linePosArray[pIdx + 4] = y2;
        linePosArray[pIdx + 5] = z2;

        lineColArray[pIdx] = r * fadeTo;
        lineColArray[pIdx + 1] = g * fadeTo;
        lineColArray[pIdx + 2] = b * fadeTo;
        lineColArray[pIdx + 3] = r;
        lineColArray[pIdx + 4] = g;
        lineColArray[pIdx + 5] = b;
        segCount++;
      };

      // Input -> Conv1: sample active pixels on Input to top Conv1 channels
      const c1MeanMax = Math.max(...res.conv1ChannelMean, 1e-6);
      const sampleAnchors = [
        [8, 8],
        [14, 7],
        [19, 10],
        [14, 14],
        [10, 19],
        [18, 20],
      ];
      for (let a = 0; a < sampleAnchors.length; a++) {
        const [gx, gy] = sampleAnchors[a];
        const intensity = res.input[gy * 28 + gx];
        const strength = 0.25 + intensity * 0.75;
        const localX = (gx / 27 - 0.5) * inputSlice.planeSize;
        const localY = (0.5 - gy / 27) * inputSlice.planeSize;
        const wx = inputSlice.position.x + localX * Math.cos(PLANE_Y_ROT);
        const wy = inputSlice.position.y + localY;
        const wz = -localX * Math.sin(PLANE_Y_ROT);

        for (let c = 0; c < 8; c += 2) {
          const chScore = res.conv1ChannelMean[c] / c1MeanMax;
          if (chScore < 0.18) continue;
          const target = conv1Slices[c].position;
          const tAlpha = 0.14 + chScore * strength * 0.34;
          pushSegment(wx, wy, wz, target.x, 0.25 + localY * 0.78, wz * 0.75, 0.2 * tAlpha, 0.82 * tAlpha, 0.56 * tAlpha);
        }
      }

      // Conv1 -> Pool1 (same channel mapping)
      const p1MeanMax = Math.max(...res.pool1ChannelMean, 1e-6);
      for (let c = 0; c < 8; c++) {
        const score = res.pool1ChannelMean[c] / p1MeanMax;
        if (score < 0.15) continue;
        const pA = conv1Slices[c].position;
        const pB = pool1Slices[c].position;
        const alpha = 0.14 + score * 0.32;
        for (const yOff of [-0.72, 0, 0.72]) {
          pushSegment(pA.x, 0.25 + yOff, 0, pB.x, 0.25 + yOff * 0.82, 0, 0.16 * alpha, 0.78 * alpha, 0.62 * alpha);
        }
      }

      // Pool1 -> Conv2 (top 2 input channels per Conv2 output channel)
      const c2MeanMax = Math.max(...res.conv2ChannelMean, 1e-6);
      for (let oc = 0; oc < 16; oc++) {
        const ocScore = res.conv2ChannelMean[oc] / c2MeanMax;
        if (ocScore < 0.2) continue;
        let bestIc = 0;
        let secondIc = 1;
        let bestW = -1;
        let secondW = -1;
        for (let ic = 0; ic < 8; ic++) {
          const s = res.pool1ChannelMean[ic] * conv2KernelStrength[oc * 8 + ic];
          if (s > bestW) {
            secondW = bestW;
            secondIc = bestIc;
            bestW = s;
            bestIc = ic;
          } else if (s > secondW) {
            secondW = s;
            secondIc = ic;
          }
        }
        const yOff = ((oc / 15) - 0.5) * 1.35;
        const dst = conv2Slices[oc].position;
        for (const ic of [bestIc, secondIc]) {
          const src = pool1Slices[ic].position;
          const alpha = 0.13 + ocScore * 0.28;
          pushSegment(src.x, 0.25 + yOff * 0.9, 0, dst.x, 0.25 + yOff, 0, 0.22 * alpha, 0.64 * alpha, 0.86 * alpha);
        }
      }

      // Conv2 -> Pool2 (channel to channel)
      const p2MeanMax = Math.max(...res.pool2ChannelMean, 1e-6);
      for (let c = 0; c < 16; c++) {
        const score = res.pool2ChannelMean[c] / p2MeanMax;
        if (score < 0.18) continue;
        const src = conv2Slices[c].position;
        const dst = pool2Slices[c].position;
        const yOff = ((c / 15) - 0.5) * 1.1;
        const alpha = 0.14 + score * 0.3;
        pushSegment(src.x, 0.25 + yOff, 0, dst.x, 0.25 + yOff * 0.8, 0, 0.42 * alpha, 0.48 * alpha, 0.88 * alpha);
      }

      // Pool2 -> FC1 (top 2 contributing Pool2 channels per active FC1 neuron)
      for (let j = 0; j < 32; j++) {
        const act = res.fc1[j] * fcInv;
        if (act < 0.16) continue;
        let bestC = 0;
        let secondC = 1;
        let bestS = -Infinity;
        let secondS = -Infinity;
        const row = j * 16;
        for (let c = 0; c < 16; c++) {
          const s = res.pool2ToFc1ChannelStrength[row + c];
          if (s > bestS) {
            secondS = bestS;
            secondC = bestC;
            bestS = s;
            bestC = c;
          } else if (s > secondS) {
            secondS = s;
            secondC = c;
          }
        }
        const dst = fcPositions[j];
        for (const c of [bestC, secondC]) {
          const src = pool2Slices[c].position;
          const alpha = 0.14 + act * 0.34;
          pushSegment(
            src.x,
            0.25 + ((c / 15) - 0.5) * 0.9,
            0,
            dst.x,
            dst.y,
            dst.z,
            0.52 * alpha,
            0.44 * alpha,
            0.82 * alpha,
          );
        }
      }

      // FC1 -> Output (highlight vivid converging emerald beams into winning digit!)
      const winner = res.predictedDigit;
      if (winner >= 0) {
        const contribs: { j: number; score: number }[] = [];
        for (let j = 0; j < 32; j++) {
          const val = res.fc1ToOutputSignal[winner * 32 + j];
          if (val > 0.05) {
            contribs.push({ j, score: val });
          }
        }
        contribs.sort((a, b) => b.score - a.score);
        const topScore = contribs[0]?.score ?? 1;
        const winPos = outPositions[winner];

        for (let k = 0; k < Math.min(contribs.length, 16); k++) {
          const { j, score } = contribs[k];
          const norm = score / Math.max(topScore, 1e-6);
          const src = fcPositions[j];
          const glow = 0.28 + norm * 0.72;
          pushSegment(
            src.x,
            src.y,
            src.z,
            winPos.x,
            winPos.y,
            winPos.z,
            0.22 * glow,
            0.94 * glow,
            0.52 * glow,
            0.55,
          );
        }

        // Subtle secondary lines for runner-up classes
        for (let o = 0; o < 10; o++) {
          if (o === winner || res.probabilities[o] < 0.01) continue;
          const p = res.probabilities[o];
          const dst = outPositions[o];
          for (let j = 0; j < 32; j += 3) {
            const val = res.fc1ToOutputSignal[o * 32 + j];
            if (val > 0.2) {
              const src = fcPositions[j];
              const a = 0.08 + p * 0.35;
              pushSegment(src.x, src.y, src.z, dst.x, dst.y, dst.z, 0.2 * a, 0.65 * a, 0.55 * a);
            }
          }
        }
      }

      lineGeom.setDrawRange(0, segCount * 2);
      (lineGeom.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      (lineGeom.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
    };

    syncSceneFnRef.current = syncSceneData;
    syncSceneData();

    // Hover raycasting ("悬停查看映射")
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    const buildHoverInfo = (obj: THREE.Object3D): HoverInfo | null => {
      const { kind, channel } = obj.userData as { kind?: LayerKind; channel?: number };
      if (!kind || channel === undefined) return null;
      const res = resultRef.current;

      const extractSlice = (
        arr: Float32Array,
        w: number,
        h: number,
        ch: number,
        title: string,
        subtitle: string,
      ): HoverInfo => {
        const len = w * h;
        const sub = arr.slice(ch * len, (ch + 1) * len);
        let maxV = 0;
        let sumV = 0;
        for (let i = 0; i < len; i++) {
          if (sub[i] > maxV) maxV = sub[i];
          sumV += sub[i];
        }
        return {
          kind,
          title,
          subtitle,
          channelIndex: ch,
          width: w,
          height: h,
          values: sub,
          maxValue: maxV,
          meanValue: sumV / len,
        };
      };

      if (kind === 'input') {
        return extractSlice(res.input, 28, 28, 0, '输入层', '28×28 · 归一化灰度输入');
      }
      if (kind === 'conv1') {
        return extractSlice(res.conv1, 24, 24, channel, `卷积 1 · 通道 #${channel + 1}`, '24×24 · 5×5 卷积 + ReLU');
      }
      if (kind === 'pool1') {
        return extractSlice(res.pool1, 12, 12, channel, `池化 1 · 通道 #${channel + 1}`, '12×12 · 2×2 最大池化');
      }
      if (kind === 'conv2') {
        return extractSlice(res.conv2, 10, 10, channel, `卷积 2 · 通道 #${channel + 1}`, '10×10 · 3×3 卷积 + ReLU');
      }
      if (kind === 'pool2') {
        return extractSlice(res.pool2, 5, 5, channel, `池化 2 · 通道 #${channel + 1}`, '5×5 · 2×2 最大池化');
      }
      if (kind === 'fc1') {
        return {
          kind: 'fc1',
          title: `全连接层 · 神经元 #${channel + 1}`,
          subtitle: '400 → 32 · ReLU 激活',
          channelIndex: channel,
          scalarValue: res.fc1[channel],
        };
      }
      return {
        kind: 'output',
        title: `输出层 · 数字 ${channel}`,
        subtitle: 'Softmax 分类输出',
        channelIndex: channel,
        scalarValue: res.logits[channel],
        probability: res.probabilities[channel],
      };
    };

    const resetSliceHighlight = (obj: THREE.Object3D | null) => {
      if (!obj) return;
      const found = slices.find((s) => s.mesh === obj);
      if (found) {
        const bMat = found.border.material as THREE.LineBasicMaterial;
        bMat.color.copy(found.baseBorderColor);
        bMat.opacity = found.kind === 'input' ? 0.9 : 0.34;
      }
    };

    const handlePointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      const hitObj = hits[0]?.object ?? null;

      if (hitObj !== hoveredObject) {
        resetSliceHighlight(hoveredObject);
        hoveredObject = hitObj;

        if (hitObj) {
          const found = slices.find((s) => s.mesh === hitObj);
          if (found) {
            const bMat = found.border.material as THREE.LineBasicMaterial;
            bMat.color.set('#fef08a');
            bMat.opacity = 1;
          }
          renderer.domElement.style.cursor = 'pointer';
          setHoverInfo(buildHoverInfo(hitObj));
        } else {
          renderer.domElement.style.cursor = 'grab';
          setHoverInfo(null);
        }
      }
    };

    const handlePointerLeave = () => {
      resetSliceHighlight(hoveredObject);
      hoveredObject = null;
      setHoverInfo(null);
    };

    renderer.domElement.style.cursor = 'grab';
    renderer.domElement.addEventListener('pointermove', handlePointerMove);
    renderer.domElement.addEventListener('pointerleave', handlePointerLeave);

    // Project bottom anchors for aligned 2D layer labels every frame
    const tempVec = new THREE.Vector3();
    let frameId = 0;

    const animate = () => {
      frameId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);

      const width = mount.clientWidth;
      const height = mount.clientHeight;
      for (let i = 0; i < LAYER_SPECS.length; i++) {
        const el = labelRefs.current[i];
        if (!el) continue;
        tempVec.set(LAYER_SPECS[i].anchorX, -2.38, 0).project(camera);
        const visible = tempVec.z < 1 && tempVec.x > -1.08 && tempVec.x < 1.08;
        if (!visible) {
          el.style.opacity = '0';
        } else {
          const sx = (tempVec.x * 0.5 + 0.5) * width;
          const sy = Math.min(height - 34, Math.max(16, (-tempVec.y * 0.5 + 0.5) * height));
          el.style.opacity = '1';
          el.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -50%)`;
        }
      }
    };

    frameId = requestAnimationFrame(animate);

    const resizeObserver = new ResizeObserver(() => {
      if (!mount) return;
      const w = mount.clientWidth;
      const h = Math.max(mount.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(mount);

    return () => {
      cancelAnimationFrame(frameId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointermove', handlePointerMove);
      renderer.domElement.removeEventListener('pointerleave', handlePointerLeave);
      controls.dispose();
      for (const item of disposables) {
        item.dispose();
      }
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
    };
  }, []);

  const toggleFullscreen = async () => {
    const el = containerRef.current;
    if (!el) return;
    try {
      if (!document.fullscreenElement) {
        await el.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // Fallback if fullscreen API is unavailable in sandboxed iframe
      setIsFullscreen((prev) => !prev);
    }
  };

  return (
    <section
      ref={containerRef}
      aria-label="三维网络可视化"
      className={`flex flex-col overflow-hidden rounded-xl border border-white/[0.08] bg-[#10141b] shadow-[0_12px_36px_rgba(0,0,0,0.45)] ${
        isFullscreen ? 'fixed inset-3 z-50' : ''
      }`}
    >
      <div className="flex items-center justify-between border-b border-white/[0.06] px-4 py-3">
        <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
          <Box className="h-4 w-4 text-emerald-400" />
          <span>三维网络</span>
        </div>

        <div className="flex items-center gap-3">
          <button
            id="mnist-connections-toggle"
            type="button"
            role="switch"
            aria-checked={showConnections}
            onClick={() => setShowConnections((v) => !v)}
            className="inline-flex items-center gap-2 text-xs text-slate-300 transition hover:text-white"
          >
            <span
              className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
                showConnections ? 'bg-emerald-400' : 'bg-slate-700'
              }`}
            >
              <span
                className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow transition-transform ${
                  showConnections ? 'translate-x-4.5' : 'translate-x-1'
                }`}
              />
            </span>
            <span>连线</span>
          </button>

          <button
            id="mnist-reset-camera"
            type="button"
            onClick={() => resetCameraFnRef.current?.()}
            title="重置视角"
            className="inline-flex items-center justify-center rounded-md p-1.5 text-slate-400 transition hover:bg-white/[0.05] hover:text-slate-100"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>

          <button
            id="mnist-fullscreen-btn"
            type="button"
            onClick={toggleFullscreen}
            title={isFullscreen ? '退出全屏' : '全屏查看'}
            className="inline-flex items-center justify-center rounded-md p-1.5 text-slate-400 transition hover:bg-white/[0.05] hover:text-slate-100"
          >
            {isFullscreen ? (
              <Minimize2 className="h-3.5 w-3.5" />
            ) : (
              <Maximize2 className="h-3.5 w-3.5" />
            )}
          </button>
        </div>
      </div>

      <div
        ref={viewportRef}
        className={`relative w-full overflow-hidden bg-[#0c1016] ${
          isFullscreen ? 'flex-1 min-h-[480px]' : 'h-[400px] sm:h-[430px]'
        }`}
      >
        {/* Dynamic projected layer labels aligned below each 3D layer */}
        <div className="pointer-events-none absolute inset-0 overflow-hidden">
          {LAYER_SPECS.map((layer, idx) => (
            <div
              key={layer.id}
              ref={(el) => {
                labelRefs.current[idx] = el;
              }}
              className="absolute left-0 top-0 text-center transition-opacity duration-150"
              style={{ opacity: 0, willChange: 'transform' }}
            >
              <div className="whitespace-nowrap text-[11px] font-medium text-slate-200/90">
                {layer.title}
              </div>
              <div className="whitespace-nowrap font-mono text-[10px] text-slate-500">
                {layer.dims}
              </div>
            </div>
          ))}
        </div>

        {/* Hover feature map / neuron inspection popover */}
        {hoverInfo && (
          <div className="pointer-events-none absolute left-3 top-3 z-20 flex items-center gap-3 rounded-lg border border-white/12 bg-[#0b0f15]/92 p-2.5 shadow-xl backdrop-blur-md">
            <FeaturePreviewCanvas info={hoverInfo} />
            <div className="flex flex-col gap-0.5 text-xs">
              <span className="font-medium text-emerald-300">{hoverInfo.title}</span>
              <span className="text-[11px] text-slate-400">{hoverInfo.subtitle}</span>
              {hoverInfo.maxValue !== undefined && hoverInfo.meanValue !== undefined && (
                <span className="mt-1 font-mono text-[11px] text-slate-300">
                  峰值 {hoverInfo.maxValue.toFixed(2)} · 均值 {hoverInfo.meanValue.toFixed(2)}
                </span>
              )}
              {hoverInfo.kind === 'fc1' && hoverInfo.scalarValue !== undefined && (
                <span className="mt-1 font-mono text-[11px] text-slate-300">
                  ReLU 激活值: {hoverInfo.scalarValue.toFixed(3)}
                </span>
              )}
              {hoverInfo.kind === 'output' && hoverInfo.probability !== undefined && (
                <span className="mt-1 font-mono text-[11px] text-slate-300">
                  概率 {(hoverInfo.probability * 100).toFixed(2)}% · Logit{' '}
                  {(hoverInfo.scalarValue ?? 0).toFixed(2)}
                </span>
              )}
            </div>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] bg-[#0e1219] px-4 py-2 text-[11px] text-slate-400">
        <div className="flex items-center gap-2">
          <span>激活强度</span>
          <span className="text-slate-500">低</span>
          <span
            className="inline-block h-1.5 w-20 rounded-full"
            style={{
              background: 'linear-gradient(90deg, #17242a 0%, #10b981 55%, #86efac 100%)',
            }}
          />
          <span className="text-slate-300">高</span>
        </div>

        <span className="text-slate-500">拖动旋转 · 滚轮缩放 · 悬停查看映射</span>
      </div>
    </section>
  );
}
