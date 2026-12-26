import type { ExperimentMeta } from './types';
import { MnistCnnExperiment } from './mnist-cnn/MnistCnnExperiment';
import { SystolicArrayExperiment } from './systolic-array/SystolicArrayExperiment';
import { WaveFieldExperiment } from './wave-field/WaveFieldExperiment';

export const EXPERIMENTS: ExperimentMeta[] = [
  {
    id: 'mnist-cnn',
    title: '手写数字识别 3D CNN',
    tag: 'CNN',
    category: 'deep-learning',
    summary:
      '14,538 参数卷积神经网络：PyTorch 离线训练并导出 58 KB 权重，浏览器毫秒级推理并实时渲染 3D 特征图、神经元激活与连线。',
    status: 'ready',
    component: MnistCnnExperiment,
  },
  {
    id: 'systolic-array',
    title: '脉动阵列 PE 数据流',
    tag: 'TPU/NPU',
    category: 'hardware',
    summary:
      '周期精确模拟 TPU 权重驻留（WS）与 NPU 输出驻留（OS）脉动阵列、对角偏斜入队、PE 内部乘加器与零值跳过节能。',
    status: 'ready',
    component: SystolicArrayExperiment,
  },
  {
    id: 'wave-interference',
    title: '三维双波源干涉场',
    tag: 'Three.js',
    category: 'physics',
    summary: '3D 波动叠加与相位干涉实时可视化。',
    status: 'ready',
    component: WaveFieldExperiment,
  },
];

export function getExperimentById(id: string): ExperimentMeta | undefined {
  return EXPERIMENTS.find((item) => item.id === id);
}
