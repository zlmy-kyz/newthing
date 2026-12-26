# Science Principles Visualization Lab (`newthing`)

用于存放科学原理实现（Python 算法推导 / 仿真 / 模型训练）与交互式 3D/2D 网页可视化（Vite + React + TypeScript + Three.js）的统一仓库。

## 目录结构

```text
.
├── web/                  # 前端交互式可视化网站 (Vite + React + TS + Three.js + Tailwind CSS)
│   ├── public/models/    # 由 Python 脚本导出的轻量权重与预计算数据
│   └── src/
│       └── experiments/  # 每个科学原理一个独立模块，并在 registry.ts 注册
├── python/               # Python 科学计算、数值仿真与离线模型训练环境 (uv + venv)
│   ├── src/newthing_lab/ # 公共工具（如模型权重导出至前端）
│   ├── experiments/      # 各科学原理的 Python 实现与训练脚本
│   └── tests/            # pytest 单元测试
└── Makefile              # 常用命令快捷入口
```

## 快速开始

### 1. 安装依赖

```bash
# 前端依赖
pnpm --dir web install

# Python 基础科学计算依赖 (NumPy / SciPy / pytest)
uv sync --project python

# 可选：需要训练 PyTorch 模型（如 MNIST CNN）时安装 CPU 版 PyTorch
uv sync --project python --extra ml
```

### 2. 开发与验证

```bash
# 启动前端开发服务器 (默认 http://localhost:5173)
pnpm --dir web dev

# 前端类型检查、构建与测试
pnpm --dir web typecheck
pnpm --dir web build
pnpm --dir web test

# 运行 Python 测试
uv run --project python pytest
```

也可以直接使用 `make`：`make setup`、`make dev`、`make build`、`make test`。

## 添加新的科学原理实验

1. **算法/模型侧（可选）**：在 `python/experiments/<topic>/` 中编写原理验证或模型训练脚本，使用 `newthing_lab.export_utils.export_tensor_bundle` 将轻量权重或采样数据导出到 `web/public/models/<topic>/`。
2. **前端可视化侧**：在 `web/src/experiments/<topic>/` 中创建交互组件，并在 `web/src/experiments/registry.ts` 中注册元数据与组件入口即可自动出现在导航目录中。
