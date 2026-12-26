export interface TensorSpec {
  shape: number[];
  dtype: string;
  byteOffset: number;
  byteLength: number;
  length: number;
}

export interface MnistManifest {
  format: string;
  endianness: string;
  totalBytes: number;
  metadata: {
    modelName: string;
    dataset: string;
    inputShape: number[];
    numClasses: number;
    totalParams: number;
    testAccuracy: number;
  };
  tensors: Record<string, TensorSpec>;
}

export interface MnistSample {
  digit: number;
  mnistTestIndex: number;
  pixels: number[];
  referenceLogits: number[];
  referenceProbs: number[];
}

export interface MnistCnnWeights {
  conv1Weight: Float32Array; // [8, 1, 5, 5]
  conv1Bias: Float32Array;   // [8]
  conv2Weight: Float32Array; // [16, 8, 3, 3]
  conv2Bias: Float32Array;   // [16]
  fc1Weight: Float32Array;   // [32, 400]
  fc1Bias: Float32Array;     // [32]
  fc2Weight: Float32Array;   // [10, 32]
  fc2Bias: Float32Array;     // [10]
  totalParams: number;
  testAccuracy: number;
}

export interface MnistInferenceResult {
  input: Float32Array;        // 1 * 28 * 28
  conv1: Float32Array;        // 8 * 24 * 24
  pool1: Float32Array;        // 8 * 12 * 12
  conv2: Float32Array;        // 16 * 10 * 10
  pool2: Float32Array;        // 16 * 5 * 5 (400)
  fc1: Float32Array;          // 32
  logits: Float32Array;       // 10
  probabilities: Float32Array;// 10
  predictedDigit: number;
  confidence: number;
  inferenceMs: number;
  hasInput: boolean;
  conv1Max: number;
  pool1Max: number;
  conv2Max: number;
  pool2Max: number;
  fc1Max: number;
  conv1ChannelMean: Float32Array; // [8]
  pool1ChannelMean: Float32Array; // [8]
  conv2ChannelMean: Float32Array; // [16]
  pool2ChannelMean: Float32Array; // [16]
  fc1ToOutputSignal: Float32Array; // [10 * 32], fc1[j] * fc2Weight[o, j]
  pool2ToFc1ChannelStrength: Float32Array; // [32 * 16], abs contribution from pool2 channel c -> fc1 neuron j
}

export function parseMnistCnnWeights(
  manifest: MnistManifest,
  buffer: ArrayBuffer,
): MnistCnnWeights {
  const slice = (name: string): Float32Array => {
    const spec = manifest.tensors[name];
    if (!spec) {
      throw new Error(`Missing tensor "${name}" in manifest`);
    }
    return new Float32Array(buffer.slice(spec.byteOffset, spec.byteOffset + spec.byteLength));
  };

  return {
    conv1Weight: slice('conv1.weight'),
    conv1Bias: slice('conv1.bias'),
    conv2Weight: slice('conv2.weight'),
    conv2Bias: slice('conv2.bias'),
    fc1Weight: slice('fc1.weight'),
    fc1Bias: slice('fc1.bias'),
    fc2Weight: slice('fc2.weight'),
    fc2Bias: slice('fc2.bias'),
    totalParams: manifest.metadata.totalParams,
    testAccuracy: manifest.metadata.testAccuracy,
  };
}

export async function loadMnistCnnBundle(baseUrl = '/models/mnist-cnn'): Promise<{
  weights: MnistCnnWeights;
  samples: MnistSample[];
}> {
  const [manifestRes, weightsRes, samplesRes] = await Promise.all([
    fetch(`${baseUrl}/manifest.json`),
    fetch(`${baseUrl}/weights.bin`),
    fetch(`${baseUrl}/samples.json`),
  ]);

  if (!manifestRes.ok || !weightsRes.ok || !samplesRes.ok) {
    throw new Error('Failed to load MNIST CNN model assets');
  }

  const [manifest, buffer, samples] = await Promise.all([
    manifestRes.json() as Promise<MnistManifest>,
    weightsRes.arrayBuffer(),
    samplesRes.json() as Promise<MnistSample[]>,
  ]);

  return {
    weights: parseMnistCnnWeights(manifest, buffer),
    samples,
  };
}

export function createEmptyInferenceResult(): MnistInferenceResult {
  return {
    input: new Float32Array(28 * 28),
    conv1: new Float32Array(8 * 24 * 24),
    pool1: new Float32Array(8 * 12 * 12),
    conv2: new Float32Array(16 * 10 * 10),
    pool2: new Float32Array(16 * 5 * 5),
    fc1: new Float32Array(32),
    logits: new Float32Array(10),
    probabilities: new Float32Array(10),
    predictedDigit: -1,
    confidence: 0,
    inferenceMs: 0,
    hasInput: false,
    conv1Max: 1,
    pool1Max: 1,
    conv2Max: 1,
    pool2Max: 1,
    fc1Max: 1,
    conv1ChannelMean: new Float32Array(8),
    pool1ChannelMean: new Float32Array(8),
    conv2ChannelMean: new Float32Array(16),
    pool2ChannelMean: new Float32Array(16),
    fc1ToOutputSignal: new Float32Array(10 * 32),
    pool2ToFc1ChannelStrength: new Float32Array(32 * 16),
  };
}

export function runMnistCnnInference(
  weights: MnistCnnWeights,
  input28x28: Float32Array,
): MnistInferenceResult {
  let inkSum = 0;
  for (let i = 0; i < 784; i++) {
    inkSum += input28x28[i];
  }
  if (inkSum < 1e-3) {
    return createEmptyInferenceResult();
  }

  const t0 = performance.now();

  const {
    conv1Weight,
    conv1Bias,
    conv2Weight,
    conv2Bias,
    fc1Weight,
    fc1Bias,
    fc2Weight,
    fc2Bias,
  } = weights;

  // 1. Conv1: [1, 28, 28] -> [8, 24, 24] with 5x5 kernel + ReLU
  const conv1 = new Float32Array(8 * 24 * 24);
  const conv1ChannelMean = new Float32Array(8);
  let conv1Max = 1e-6;

  for (let oc = 0; oc < 8; oc++) {
    const bias = conv1Bias[oc];
    const wBase = oc * 25;
    const outBase = oc * 576;
    let chSum = 0;

    for (let oy = 0; oy < 24; oy++) {
      const rowOut = outBase + oy * 24;
      for (let ox = 0; ox < 24; ox++) {
        let sum = bias;
        for (let ky = 0; ky < 5; ky++) {
          const inRow = (oy + ky) * 28 + ox;
          const wRow = wBase + ky * 5;
          sum +=
            input28x28[inRow] * conv1Weight[wRow] +
            input28x28[inRow + 1] * conv1Weight[wRow + 1] +
            input28x28[inRow + 2] * conv1Weight[wRow + 2] +
            input28x28[inRow + 3] * conv1Weight[wRow + 3] +
            input28x28[inRow + 4] * conv1Weight[wRow + 4];
        }
        const act = sum > 0 ? sum : 0;
        conv1[rowOut + ox] = act;
        chSum += act;
        if (act > conv1Max) conv1Max = act;
      }
    }
    conv1ChannelMean[oc] = chSum / 576;
  }

  // 2. Pool1: [8, 24, 24] -> [8, 12, 12] with 2x2 MaxPool
  const pool1 = new Float32Array(8 * 12 * 12);
  const pool1ChannelMean = new Float32Array(8);
  let pool1Max = 1e-6;

  for (let c = 0; c < 8; c++) {
    const inBase = c * 576;
    const outBase = c * 144;
    let chSum = 0;

    for (let py = 0; py < 12; py++) {
      const r0 = inBase + py * 2 * 24;
      const r1 = r0 + 24;
      const outRow = outBase + py * 12;
      for (let px = 0; px < 12; px++) {
        const ix = px * 2;
        const m0 = conv1[r0 + ix] > conv1[r0 + ix + 1] ? conv1[r0 + ix] : conv1[r0 + ix + 1];
        const m1 = conv1[r1 + ix] > conv1[r1 + ix + 1] ? conv1[r1 + ix] : conv1[r1 + ix + 1];
        const val = m0 > m1 ? m0 : m1;
        pool1[outRow + px] = val;
        chSum += val;
        if (val > pool1Max) pool1Max = val;
      }
    }
    pool1ChannelMean[c] = chSum / 144;
  }

  // 3. Conv2: [8, 12, 12] -> [16, 10, 10] with 3x3 kernel + ReLU
  const conv2 = new Float32Array(16 * 10 * 10);
  const conv2ChannelMean = new Float32Array(16);
  let conv2Max = 1e-6;

  for (let oc = 0; oc < 16; oc++) {
    const bias = conv2Bias[oc];
    const wOutBase = oc * 8 * 9;
    const outBase = oc * 100;
    let chSum = 0;

    for (let oy = 0; oy < 10; oy++) {
      const rowOut = outBase + oy * 10;
      for (let ox = 0; ox < 10; ox++) {
        let sum = bias;
        for (let ic = 0; ic < 8; ic++) {
          const inBase = ic * 144 + oy * 12 + ox;
          const wBase = wOutBase + ic * 9;
          sum +=
            pool1[inBase] * conv2Weight[wBase] +
            pool1[inBase + 1] * conv2Weight[wBase + 1] +
            pool1[inBase + 2] * conv2Weight[wBase + 2] +
            pool1[inBase + 12] * conv2Weight[wBase + 3] +
            pool1[inBase + 13] * conv2Weight[wBase + 4] +
            pool1[inBase + 14] * conv2Weight[wBase + 5] +
            pool1[inBase + 24] * conv2Weight[wBase + 6] +
            pool1[inBase + 25] * conv2Weight[wBase + 7] +
            pool1[inBase + 26] * conv2Weight[wBase + 8];
        }
        const act = sum > 0 ? sum : 0;
        conv2[rowOut + ox] = act;
        chSum += act;
        if (act > conv2Max) conv2Max = act;
      }
    }
    conv2ChannelMean[oc] = chSum / 100;
  }

  // 4. Pool2: [16, 10, 10] -> [16, 5, 5] (400) with 2x2 MaxPool
  const pool2 = new Float32Array(16 * 5 * 5);
  const pool2ChannelMean = new Float32Array(16);
  let pool2Max = 1e-6;

  for (let c = 0; c < 16; c++) {
    const inBase = c * 100;
    const outBase = c * 25;
    let chSum = 0;

    for (let py = 0; py < 5; py++) {
      const r0 = inBase + py * 2 * 10;
      const r1 = r0 + 10;
      const outRow = outBase + py * 5;
      for (let px = 0; px < 5; px++) {
        const ix = px * 2;
        const m0 = conv2[r0 + ix] > conv2[r0 + ix + 1] ? conv2[r0 + ix] : conv2[r0 + ix + 1];
        const m1 = conv2[r1 + ix] > conv2[r1 + ix + 1] ? conv2[r1 + ix] : conv2[r1 + ix + 1];
        const val = m0 > m1 ? m0 : m1;
        pool2[outRow + px] = val;
        chSum += val;
        if (val > pool2Max) pool2Max = val;
      }
    }
    pool2ChannelMean[c] = chSum / 25;
  }

  // 5. FC1: 400 -> 32 + ReLU
  const fc1 = new Float32Array(32);
  const pool2ToFc1ChannelStrength = new Float32Array(32 * 16);
  let fc1Max = 1e-6;

  for (let j = 0; j < 32; j++) {
    let sum = fc1Bias[j];
    const wRow = j * 400;
    for (let c = 0; c < 16; c++) {
      const pBase = c * 25;
      const wCh = wRow + pBase;
      let chContrib = 0;
      for (let k = 0; k < 25; k++) {
        chContrib += pool2[pBase + k] * fc1Weight[wCh + k];
      }
      sum += chContrib;
      pool2ToFc1ChannelStrength[j * 16 + c] = chContrib;
    }
    const act = sum > 0 ? sum : 0;
    fc1[j] = act;
    if (act > fc1Max) fc1Max = act;
  }

  // 6. FC2 (Output): 32 -> 10
  const logits = new Float32Array(10);
  const fc1ToOutputSignal = new Float32Array(10 * 32);
  let maxLogit = -Infinity;

  for (let o = 0; o < 10; o++) {
    let sum = fc2Bias[o];
    const wRow = o * 32;
    const sigRow = o * 32;
    for (let j = 0; j < 32; j++) {
      const contrib = fc1[j] * fc2Weight[wRow + j];
      sum += contrib;
      fc1ToOutputSignal[sigRow + j] = contrib;
    }
    logits[o] = sum;
    if (sum > maxLogit) maxLogit = sum;
  }

  // 7. Softmax
  const probabilities = new Float32Array(10);
  let expSum = 0;
  for (let o = 0; o < 10; o++) {
    const e = Math.exp(logits[o] - maxLogit);
    probabilities[o] = e;
    expSum += e;
  }

  let predictedDigit = 0;
  let confidence = -1;
  for (let o = 0; o < 10; o++) {
    const p = probabilities[o] / expSum;
    probabilities[o] = p;
    if (p > confidence) {
      confidence = p;
      predictedDigit = o;
    }
  }

  const inferenceMs = performance.now() - t0;

  return {
    input: new Float32Array(input28x28),
    conv1,
    pool1,
    conv2,
    pool2,
    fc1,
    logits,
    probabilities,
    predictedDigit,
    confidence,
    inferenceMs,
    hasInput: true,
    conv1Max,
    pool1Max,
    conv2Max,
    pool2Max,
    fc1Max,
    conv1ChannelMean,
    pool1ChannelMean,
    conv2ChannelMean,
    pool2ChannelMean,
    fc1ToOutputSignal,
    pool2ToFc1ChannelStrength,
  };
}
