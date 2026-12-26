import type { ComponentType } from 'react';

export type ExperimentCategory =
  | 'deep-learning'
  | 'hardware'
  | 'physics'
  | 'mathematics'
  | 'algorithms';

export interface ExperimentMeta {
  id: string;
  title: string;
  tag: string;
  category: ExperimentCategory;
  summary: string;
  status: 'ready' | 'planned';
  component?: ComponentType;
}
