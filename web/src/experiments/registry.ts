import type { ExperimentMeta } from './types';
import { WaveFieldExperiment } from './wave-field/WaveFieldExperiment';

export const EXPERIMENTS: ExperimentMeta[] = [
  {
    id: 'wave-interference',
    title: '三维双波源干涉场',
    tag: 'Three.js',
    category: 'physics',
    summary: '项目骨架内置的 3D WebGL 交互模板，验证 Three.js 渲染、轨道相机控制与实时参数调节。',
    status: 'ready',
    component: WaveFieldExperiment,
  },
  {
    id: 'mnist-cnn',
    title: '手写数字识别 3D CNN',
    tag: 'CNN',
    category: 'deep-learning',
    summary: '待实现：Python 离线训练轻量卷积神经网络并导出权重，前端实时推理并展示 3D 特征图与激活连线。',
    status: 'planned',
  },
];

export function getExperimentById(id: string): ExperimentMeta | undefined {
  return EXPERIMENTS.find((item) => item.id === id);
}
