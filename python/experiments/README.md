# Python 科学原理实验目录

将每个科学原理的数值模拟、公式验证或模型训练脚本放在各自的子目录中，例如：

- `python/experiments/mnist_cnn/train.py`：训练轻量 CNN 并调用 `newthing_lab.export_tensor_bundle(...)` 导出权重到 `web/public/models/mnist-cnn/`。
- `python/experiments/fourier_epicycles/`：傅里叶级数分解与采样验证脚本。

运行示例：

```bash
uv run --project python python python/experiments/<topic>/<script>.py
```
