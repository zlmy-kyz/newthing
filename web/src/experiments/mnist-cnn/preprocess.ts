/**
 * Convert an HTML drawing canvas into an MNIST-aligned 28x28 Float32Array in [0, 1].
 *
 * Follows standard MNIST normalization:
 * 1. Extract bounding box of drawn strokes.
 * 2. Aspect-ratio-preserving resize so the longest side fits inside 20x20.
 * 3. Shift the digit so its center of mass sits at pixel (14, 14) within 28x28.
 */
export function preprocessCanvasTo28x28(sourceCanvas: HTMLCanvasElement): {
  pixels: Float32Array;
  hasInk: boolean;
} {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;
  const sCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  if (!sCtx) {
    return { pixels: new Float32Array(784), hasInk: false };
  }

  const srcData = sCtx.getImageData(0, 0, sw, sh).data;

  let minX = sw;
  let minY = sh;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < sh; y++) {
    const row = y * sw;
    for (let x = 0; x < sw; x++) {
      const idx = (row + x) * 4;
      // Alpha channel cleanly tracks drawn stroke intensity on our transparent ink layer
      const alpha = srcData[idx + 3];
      if (alpha > 12) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return { pixels: new Float32Array(784), hasInk: false };
  }

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const maxDim = Math.max(bw, bh);
  const targetBox = 20;
  const scale = targetBox / maxDim;
  const scaledW = Math.max(1, Math.round(bw * scale));
  const scaledH = Math.max(1, Math.round(bh * scale));

  // First draw cropped digit into a 28x28 canvas centered by bounding box
  const tempCanvas = document.createElement('canvas');
  tempCanvas.width = 28;
  tempCanvas.height = 28;
  const tCtx = tempCanvas.getContext('2d', { willReadFrequently: true });
  if (!tCtx) {
    return { pixels: new Float32Array(784), hasInk: false };
  }

  tCtx.imageSmoothingEnabled = true;
  tCtx.imageSmoothingQuality = 'high';
  const dx = Math.round((28 - scaledW) / 2);
  const dy = Math.round((28 - scaledH) / 2);
  tCtx.drawImage(sourceCanvas, minX, minY, bw, bh, dx, dy, scaledW, scaledH);

  // Compute center of mass in the 28x28 buffer and shift to (13.5, 13.5)
  const tempData = tCtx.getImageData(0, 0, 28, 28).data;
  let mass = 0;
  let cx = 0;
  let cy = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = tempData[(y * 28 + x) * 4 + 3] / 255;
      mass += v;
      cx += x * v;
      cy += y * v;
    }
  }

  const centeredCanvas = document.createElement('canvas');
  centeredCanvas.width = 28;
  centeredCanvas.height = 28;
  const cCtx = centeredCanvas.getContext('2d', { willReadFrequently: true });
  if (!cCtx) {
    return { pixels: new Float32Array(784), hasInk: false };
  }

  const shiftX = mass > 0 ? Math.round(13.5 - cx / mass) : 0;
  const shiftY = mass > 0 ? Math.round(13.5 - cy / mass) : 0;
  const clampedShiftX = Math.max(-4, Math.min(4, shiftX));
  const clampedShiftY = Math.max(-4, Math.min(4, shiftY));

  cCtx.drawImage(tempCanvas, clampedShiftX, clampedShiftY);

  const finalData = cCtx.getImageData(0, 0, 28, 28).data;
  const pixels = new Float32Array(784);
  let maxVal = 0;
  for (let i = 0; i < 784; i++) {
    const val = finalData[i * 4 + 3] / 255;
    pixels[i] = val;
    if (val > maxVal) maxVal = val;
  }

  if (maxVal > 0.05 && maxVal < 0.99) {
    const gain = 1 / maxVal;
    for (let i = 0; i < 784; i++) {
      pixels[i] = Math.min(1, pixels[i] * gain);
    }
  }

  return { pixels, hasInk: true };
}

/** Convert a 0..255 integer sample array (length 784) to normalized Float32Array in [0, 1]. */
export function samplePixelsToFloat32(u8Pixels: number[]): Float32Array {
  const out = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    out[i] = (u8Pixels[i] ?? 0) / 255;
  }
  return out;
}
