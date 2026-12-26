import { describe, expect, it } from 'vitest';
import {
  generatePresetMatrices,
  matmulReference,
  simulateSystolicArray,
} from '../experiments/systolic-array/systolicEngine';

describe('Systolic Array cycle-accurate simulator', () => {
  for (const size of [3, 4, 5]) {
    for (const mode of ['weight-stationary', 'output-stationary'] as const) {
      it(`computes exact C = A x W in ${mode} mode for ${size}x${size} array`, () => {
        const { matrixA, matrixW } = generatePresetMatrices(size, 'dense-int8', size + 7);
        const expected = matmulReference(matrixA, matrixW);
        const sim = simulateSystolicArray(matrixA, matrixW, mode, false);

        expect(sim.totalCycles).toBe(3 * size - 2);
        const finalSnapshot = sim.cycles[sim.cycles.length - 1];
        expect(finalSnapshot.outputMatrix).toEqual(expected);
        expect(finalSnapshot.cumulativeMacs).toBe(size * size * size);
        expect(finalSnapshot.cumulativeSkippedMacs).toBe(0);
      });
    }
  }

  it('skips zero-operand MACs in NPU zero-skip mode while preserving exact output', () => {
    const { matrixA, matrixW } = generatePresetMatrices(4, 'sparse-npu', 42);
    const denseSim = simulateSystolicArray(matrixA, matrixW, 'output-stationary', false);
    const sparseSim = simulateSystolicArray(matrixA, matrixW, 'output-stationary', true);

    const denseFinal = denseSim.cycles[denseSim.cycles.length - 1];
    const sparseFinal = sparseSim.cycles[sparseSim.cycles.length - 1];

    expect(sparseFinal.outputMatrix).toEqual(denseFinal.outputMatrix);
    expect(sparseFinal.cumulativeSkippedMacs).toBeGreaterThan(0);
    expect(sparseFinal.cumulativeMacs + sparseFinal.cumulativeSkippedMacs).toBe(64);
  });

  it('produces diagonal wavefront timing where PE[r][c] activates on t = step + r + c', () => {
    const { matrixA, matrixW } = generatePresetMatrices(4, 'identity', 1);
    const sim = simulateSystolicArray(matrixA, matrixW, 'weight-stationary', false);

    // At cycle t = 0, only PE[0][0] is active
    expect(sim.cycles[0].pes[0][0].status).toBe('active');
    expect(sim.cycles[0].pes[0][1].status).toBe('idle');
    expect(sim.cycles[0].pes[1][0].status).toBe('idle');

    // At cycle t = 1, anti-diagonal PE[0][1] and PE[1][0] activate alongside PE[0][0]
    expect(sim.cycles[1].pes[0][1].status).toBe('active');
    expect(sim.cycles[1].pes[1][0].status).toBe('active');
    expect(sim.cycles[1].pes[1][1].status).toBe('idle');
  });
});
