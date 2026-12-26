import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  parseMnistCnnWeights,
  runMnistCnnInference,
  type MnistManifest,
  type MnistSample,
} from '../experiments/mnist-cnn/cnnEngine';
import { samplePixelsToFloat32 } from '../experiments/mnist-cnn/preprocess';

const modelDir = resolve(process.cwd(), 'public/models/mnist-cnn');

describe('MNIST 14,538-param TypeScript CNN engine', () => {
  const manifest = JSON.parse(
    readFileSync(resolve(modelDir, 'manifest.json'), 'utf-8'),
  ) as MnistManifest;
  const binNodeBuf = readFileSync(resolve(modelDir, 'weights.bin'));
  const arrayBuffer = binNodeBuf.buffer.slice(
    binNodeBuf.byteOffset,
    binNodeBuf.byteOffset + binNodeBuf.byteLength,
  );
  const weights = parseMnistCnnWeights(manifest, arrayBuffer);
  const samples = JSON.parse(
    readFileSync(resolve(modelDir, 'samples.json'), 'utf-8'),
  ) as MnistSample[];

  it('loads exact 14,538 float32 parameters', () => {
    expect(weights.totalParams).toBe(14538);
    expect(weights.conv1Weight.length).toBe(8 * 1 * 5 * 5);
    expect(weights.conv2Weight.length).toBe(16 * 8 * 3 * 3);
    expect(weights.fc1Weight.length).toBe(32 * 400);
    expect(weights.fc2Weight.length).toBe(10 * 32);
  });

  it('matches PyTorch reference logits & probabilities on all 10 MNIST samples', () => {
    expect(samples).toHaveLength(10);

    for (const sample of samples) {
      const input = samplePixelsToFloat32(sample.pixels);
      const res = runMnistCnnInference(weights, input);

      expect(res.hasInput).toBe(true);
      expect(res.predictedDigit).toBe(sample.digit);
      expect(res.confidence).toBeGreaterThan(0.95);

      for (let i = 0; i < 10; i++) {
        expect(Math.abs(res.logits[i] - sample.referenceLogits[i])).toBeLessThan(1e-4);
        expect(Math.abs(res.probabilities[i] - sample.referenceProbs[i])).toBeLessThan(1e-4);
      }
    }
  });

  it('handles blank input gracefully', () => {
    const res = runMnistCnnInference(weights, new Float32Array(784));
    expect(res.hasInput).toBe(false);
    expect(res.predictedDigit).toBe(-1);
  });
});
