export type DataflowMode = 'weight-stationary' | 'output-stationary';

export type PresetId = 'dense-int8' | 'sparse-npu' | 'conv-im2col' | 'identity';

export type PeStatus = 'idle' | 'active' | 'zero-skip' | 'done';

export interface PeCycleState {
  row: number;
  col: number;
  status: PeStatus;
  /** Value flowing horizontally from left (activation A) */
  leftIn: number | null;
  /** Label for horizontal token, e.g. "A[1,2]" */
  leftLabel: string | null;
  /** Value flowing vertically from top (partial sum in WS, weight in OS) */
  topIn: number | null;
  /** Label for vertical token, e.g. "P" or "W[2,1]" */
  topLabel: string | null;
  /** Value held stationary inside this PE (weight in WS, running accumulator in OS) */
  stationary: number;
  /** Output leaving downward (new psum in WS, forwarded weight in OS) */
  bottomOut: number | null;
  /** Output leaving rightward (forwarded activation A) */
  rightOut: number | null;
  /** Product computed in this cycle (null if idle) */
  product: number | null;
  /** Index along reduction/batch axis active this cycle */
  stepIndex: number | null;
  /** Total non-idle MAC steps executed by this PE up to and including this cycle */
  executedSteps: number;
  /** Total zero-skipped MAC steps up to and including this cycle */
  skippedSteps: number;
}

export interface FeederToken {
  lane: number;
  /** How many cycles until entering the array (0 = entering right now, 1.. = waiting in FIFO) */
  lead: number;
  value: number;
  label: string;
}

export interface EmittedOutput {
  row: number;
  col: number;
  value: number;
  completedAtCycle: number;
}

export interface CycleSnapshot {
  cycle: number;
  totalCycles: number;
  mode: DataflowMode;
  size: number;
  pes: PeCycleState[][];
  leftFeeders: FeederToken[];
  topFeeders: FeederToken[];
  /** Output cells completed up to and including this cycle (null if not yet finished) */
  outputMatrix: (number | null)[][];
  /** Newly completed outputs on this exact cycle */
  justCompleted: EmittedOutput[];
  activePeCount: number;
  skippedPeCount: number;
  cumulativeMacs: number;
  cumulativeSkippedMacs: number;
  /** Cumulative PE utilization (%) over elapsed cycles 0..cycle */
  cumulativeUtilization: number;
  /** Instantaneous PE utilization (%) on this cycle */
  instantUtilization: number;
}

export interface SystolicSimulation {
  mode: DataflowMode;
  size: number;
  matrixA: number[][];
  matrixW: number[][];
  expectedC: number[][];
  totalCycles: number;
  /** Naive DRAM scalar reads without systolic reuse: 2 * N^3 */
  naiveMemoryReads: number;
  /** Boundary feeds entering the systolic array: 2 * N^2 */
  systolicBoundaryReads: number;
  /** Ratio naiveMemoryReads / systolicBoundaryReads (= N) */
  reuseFactor: number;
  cycles: CycleSnapshot[];
}

export function matmulReference(a: number[][], w: number[][]): number[][] {
  const rows = a.length;
  const inner = w.length;
  const cols = w[0]?.length ?? 0;
  const out: number[][] = Array.from({ length: rows }, () => Array<number>(cols).fill(0));
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let sum = 0;
      for (let k = 0; k < inner; k++) {
        sum += a[r][k] * w[k][c];
      }
      out[r][c] = sum;
    }
  }
  return out;
}

export function generatePresetMatrices(
  size: number,
  preset: PresetId,
  seed = 1,
): { matrixA: number[][]; matrixW: number[][] } {
  let state = (seed * 1664525 + 1013904223) >>> 0;
  const nextInt = (min: number, max: number) => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return min + (state % (max - min + 1));
  };

  if (preset === 'identity') {
    const matrixA = Array.from({ length: size }, (_, r) =>
      Array.from({ length: size }, (_, c) => ((r * size + c) % 5) + 1),
    );
    const matrixW = Array.from({ length: size }, (_, r) =>
      Array.from({ length: size }, (_, c) => (r === c ? 1 : 0)),
    );
    return { matrixA, matrixW };
  }

  if (preset === 'sparse-npu') {
    const matrixA = Array.from({ length: size }, () =>
      Array.from({ length: size }, () => (nextInt(0, 9) < 4 ? 0 : nextInt(1, 5))),
    );
    const matrixW = Array.from({ length: size }, () =>
      Array.from({ length: size }, () => (nextInt(0, 9) < 5 ? 0 : nextInt(-3, 4))),
    );
    // Guarantee at least some non-zero values so the output is interesting
    matrixA[0][0] = 3;
    matrixW[0][0] = 2;
    return { matrixA, matrixW };
  }

  if (preset === 'conv-im2col') {
    // Toeplitz-like Im2Col patch rows multiplied by edge/sharpen filter columns
    const baseSignal = [1, 3, 4, 2, 0, 2, 5, 3, 1];
    const matrixA = Array.from({ length: size }, (_, r) =>
      Array.from({ length: size }, (_, c) => baseSignal[(r + c) % baseSignal.length]),
    );
    const kernels = [
      [1, 0, -1, 1, 0],
      [0, 2, -1, 0, 1],
      [1, 1, 1, -1, 0],
      [-1, 2, 1, 0, -1],
      [2, -1, 0, 1, 1],
    ];
    const matrixW = Array.from({ length: size }, (_, r) =>
      Array.from({ length: size }, (_, c) => kernels[c % kernels.length][r % 5]),
    );
    return { matrixA, matrixW };
  }

  // dense-int8: small crisp signed/unsigned INT8-like values easy to verify by eye
  const matrixA = Array.from({ length: size }, () =>
    Array.from({ length: size }, () => nextInt(1, 5)),
  );
  const matrixW = Array.from({ length: size }, () =>
    Array.from({ length: size }, () => {
      const v = nextInt(-3, 4);
      return v === 0 ? 1 : v;
    }),
  );
  return { matrixA, matrixW };
}

/**
 * Simulate an N x N Systolic Array executing C = A x W cycle by cycle.
 *
 * Weight-Stationary (WS, Google TPU MXU):
 * - PE[r][c] holds stationary W[r][c].
 * - Activation A[m][r] enters row r from left at cycle t = m + r, arriving at PE[r][c] at t = m + r + c.
 * - Partial sum for C[m][c] enters col c from top (= 0) at t = m + c, arriving at PE[r][c] at t = m + r + c.
 * - Complete C[m][c] exits bottom of PE[N-1][c] at end of cycle t = m + (N-1) + c.
 *
 * Output-Stationary (OS, common Edge NPU):
 * - PE[r][c] accumulates C[r][c] in place.
 * - Activation A[r][k] enters row r from left at cycle t = k + r, arriving at PE[r][c] at t = k + r + c.
 * - Weight W[k][c] enters col c from top at cycle t = k + c, arriving at PE[r][c] at t = k + r + c.
 * - Complete C[r][c] is ready inside PE[r][c] at end of cycle t = (N-1) + r + c.
 */
export function simulateSystolicArray(
  matrixA: number[][],
  matrixW: number[][],
  mode: DataflowMode,
  enableZeroSkip: boolean,
): SystolicSimulation {
  const n = matrixA.length;
  const expectedC = matmulReference(matrixA, matrixW);
  // Active cycles run from t = 0 through t = 3*n - 3 (total 3*n - 2 cycles)
  const totalCycles = 3 * n - 2;

  const cycles: CycleSnapshot[] = [];
  const completedOutput: (number | null)[][] = Array.from({ length: n }, () =>
    Array<number | null>(n).fill(null),
  );

  // Track persistent OS accumulators & per-PE counters across cycles
  const osAcc: number[][] = Array.from({ length: n }, () => Array<number>(n).fill(0));
  const peExecuted: number[][] = Array.from({ length: n }, () => Array<number>(n).fill(0));
  const peSkipped: number[][] = Array.from({ length: n }, () => Array<number>(n).fill(0));

  // Track WS partial sums flowing down from row r-1 to row r between cycles
  let prevWsBottomOut: (number | null)[][] = Array.from({ length: n }, () =>
    Array<number | null>(n).fill(null),
  );

  let cumulativeMacs = 0;
  let cumulativeSkippedMacs = 0;
  let cumulativeBusyPeSlots = 0;

  for (let t = 0; t < totalCycles; t++) {
    const pes: PeCycleState[][] = [];
    const nextWsBottomOut: (number | null)[][] = Array.from({ length: n }, () =>
      Array<number | null>(n).fill(null),
    );
    const justCompleted: EmittedOutput[] = [];
    let activePeCount = 0;
    let skippedPeCount = 0;

    for (let r = 0; r < n; r++) {
      const rowStates: PeCycleState[] = [];
      for (let c = 0; c < n; c++) {
        if (mode === 'weight-stationary') {
          const m = t - r - c;
          const weight = matrixW[r][c];
          if (m >= 0 && m < n) {
            const aVal = matrixA[m][r];
            const pIn = r === 0 ? 0 : (prevWsBottomOut[r - 1][c] ?? 0);
            const isZero = enableZeroSkip && (aVal === 0 || weight === 0);
            const prod = aVal * weight;
            const pOut = pIn + prod;

            nextWsBottomOut[r][c] = pOut;
            peExecuted[r][c] += 1;
            if (isZero) {
              peSkipped[r][c] += 1;
              skippedPeCount += 1;
              cumulativeSkippedMacs += 1;
            } else {
              activePeCount += 1;
              cumulativeMacs += 1;
            }
            cumulativeBusyPeSlots += 1;

            if (r === n - 1) {
              completedOutput[m][c] = pOut;
              justCompleted.push({ row: m, col: c, value: pOut, completedAtCycle: t });
            }

            rowStates.push({
              row: r,
              col: c,
              status: isZero ? 'zero-skip' : 'active',
              leftIn: aVal,
              leftLabel: `A[${m},${r}]`,
              topIn: pIn,
              topLabel: r === 0 ? '0' : `P`,
              stationary: weight,
              bottomOut: pOut,
              rightOut: aVal,
              product: prod,
              stepIndex: m,
              executedSteps: peExecuted[r][c],
              skippedSteps: peSkipped[r][c],
            });
          } else {
            const isDone = m >= n;
            rowStates.push({
              row: r,
              col: c,
              status: isDone ? 'done' : 'idle',
              leftIn: null,
              leftLabel: null,
              topIn: null,
              topLabel: null,
              stationary: weight,
              bottomOut: null,
              rightOut: null,
              product: null,
              stepIndex: null,
              executedSteps: peExecuted[r][c],
              skippedSteps: peSkipped[r][c],
            });
          }
        } else {
          // Output-Stationary mode
          const k = t - r - c;
          if (k >= 0 && k < n) {
            const aVal = matrixA[r][k];
            const wVal = matrixW[k][c];
            const isZero = enableZeroSkip && (aVal === 0 || wVal === 0);
            const prod = aVal * wVal;
            osAcc[r][c] += prod;
            peExecuted[r][c] += 1;

            if (isZero) {
              peSkipped[r][c] += 1;
              skippedPeCount += 1;
              cumulativeSkippedMacs += 1;
            } else {
              activePeCount += 1;
              cumulativeMacs += 1;
            }
            cumulativeBusyPeSlots += 1;

            if (k === n - 1) {
              completedOutput[r][c] = osAcc[r][c];
              justCompleted.push({ row: r, col: c, value: osAcc[r][c], completedAtCycle: t });
            }

            rowStates.push({
              row: r,
              col: c,
              status: isZero ? 'zero-skip' : 'active',
              leftIn: aVal,
              leftLabel: `A[${r},${k}]`,
              topIn: wVal,
              topLabel: `W[${k},${c}]`,
              stationary: osAcc[r][c],
              bottomOut: wVal,
              rightOut: aVal,
              product: prod,
              stepIndex: k,
              executedSteps: peExecuted[r][c],
              skippedSteps: peSkipped[r][c],
            });
          } else {
            const isDone = k >= n;
            rowStates.push({
              row: r,
              col: c,
              status: isDone ? 'done' : 'idle',
              leftIn: null,
              leftLabel: null,
              topIn: null,
              topLabel: null,
              stationary: osAcc[r][c],
              bottomOut: null,
              rightOut: null,
              product: null,
              stepIndex: null,
              executedSteps: peExecuted[r][c],
              skippedSteps: peSkipped[r][c],
            });
          }
        }
      }
      pes.push(rowStates);
    }

    prevWsBottomOut = nextWsBottomOut;

    // Build skewed feeder queues waiting to enter on left & top edges
    const leftFeeders: FeederToken[] = [];
    const topFeeders: FeederToken[] = [];

    for (let lane = 0; lane < n; lane++) {
      for (let step = 0; step < n; step++) {
        // Left edge: row `lane` receives item `step` at cycle `enterCycle = step + lane`
        const enterLeft = step + lane;
        const leadLeft = enterLeft - t;
        if (leadLeft >= 0) {
          if (mode === 'weight-stationary') {
            leftFeeders.push({
              lane,
              lead: leadLeft,
              value: matrixA[step][lane],
              label: `A[${step},${lane}]`,
            });
          } else {
            leftFeeders.push({
              lane,
              lead: leadLeft,
              value: matrixA[lane][step],
              label: `A[${lane},${step}]`,
            });
          }
        }

        // Top edge: col `lane` receives item `step` at cycle `enterCycle = step + lane`
        const enterTop = step + lane;
        const leadTop = enterTop - t;
        if (leadTop >= 0) {
          if (mode === 'weight-stationary') {
            topFeeders.push({
              lane,
              lead: leadTop,
              value: 0,
              label: `P[${step},${lane}]=0`,
            });
          } else {
            topFeeders.push({
              lane,
              lead: leadTop,
              value: matrixW[step][lane],
              label: `W[${step},${lane}]`,
            });
          }
        }
      }
    }

    const totalPeSlotsThisCycle = n * n;
    const busyThisCycle = activePeCount + skippedPeCount;
    const instantUtilization = (busyThisCycle / totalPeSlotsThisCycle) * 100;
    const cumulativeUtilization =
      (cumulativeBusyPeSlots / ((t + 1) * totalPeSlotsThisCycle)) * 100;

    cycles.push({
      cycle: t,
      totalCycles,
      mode,
      size: n,
      pes,
      leftFeeders,
      topFeeders,
      outputMatrix: completedOutput.map((row) => [...row]),
      justCompleted,
      activePeCount,
      skippedPeCount,
      cumulativeMacs,
      cumulativeSkippedMacs,
      cumulativeUtilization,
      instantUtilization,
    });
  }

  const naiveMemoryReads = 2 * n * n * n;
  const systolicBoundaryReads = 2 * n * n;

  return {
    mode,
    size: n,
    matrixA,
    matrixW,
    expectedC,
    totalCycles,
    naiveMemoryReads,
    systolicBoundaryReads,
    reuseFactor: n,
    cycles,
  };
}
