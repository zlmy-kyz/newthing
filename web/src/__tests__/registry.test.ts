import { describe, expect, it } from 'vitest';
import { EXPERIMENTS, getExperimentById } from '../experiments/registry';

describe('experiments registry', () => {
  it('registers unique experiment ids with at least one runnable starter', () => {
    const ids = EXPERIMENTS.map((item) => item.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(EXPERIMENTS.some((item) => item.status === 'ready' && item.component)).toBe(true);
  });

  it('looks up an experiment by id', () => {
    const starter = getExperimentById('wave-interference');
    expect(starter?.tag).toBe('Three.js');
    expect(getExperimentById('non-existent')).toBeUndefined();
  });
});
