# zerobp-brain

零外部驱动、运行时零全局反向传播（`torch.no_grad()`）、$O(1)$ 恒定显存、双时间尺度持续思考的纯神经数字微脑（目标环境：24×7 持久化 Minecraft 1.21.1，云端 E5-2698B v3 + 双 V100-16GB）。

详细工程规格书与 WP-0 ~ WP-4 战略路线图见 [`docs/SPEC_V1.md`](docs/SPEC_V1.md)。

## 核心特性（WP-1 已验证基线）

- **纯神经零 `.backward()`**：运行时无任何反向传播与外部优化器，全部依赖局部预测编码、Delta-Rule 快权重与三因子资格迹更新。
- **四合一开源 DNA 融合**：
  - `BDH` 高维稀疏正激活皮层 + 改造版 $O(1)$ 惊奇度门控 Delta-Rule 赫布快权重 $\sigma_t$
  - `HRM` 双时间尺度耦合循环态（快皮层 `z_L` + 慢皮层 `z_H`）
  - `PredictiveCoding`（TPC + MCPC）时空局部误差驰豫与随机生物噪声（断输入自发做梦）
  - `CTM` 启发式归一化熵与内感受自由能联合驱动第三因子调质 $M(t)$
- **生物稳态安全阀**：Top-5% `k-WTA` 侧抑制、自适应发放阈值（防死神经元）、神经适应疲劳、Oja 行范数约束（防 `NaN` 爆炸）、误差死区门控。
- **720p 无痛热升级生物 V1 视网膜**：默认 `1280×720`（中心 `192×192` 原生中央凹 + `128×72` 宽外周与帧差），通过纯数学 Gabor 边缘 + 颜色拮抗 + `AdaptiveAvgPool2d` 映射到固定视神经维度 `D_vis = 768`，后续可随时热升级至 1080p 零失忆。

## 快速运行（WP-1 验收门禁）

```bash
# 运行全部单元测试（含动态分辨率 360p/720p/1080p 无痛热切换与零 backward 静态检查）
python -m pytest -q

# 运行 WP-1 自动化硬门禁验收（规律突变零 BP 自适应 + 断输入做梦 + 长程稳态 + 延迟）
python benchmarks/smoke_living_brain.py
```

## 目录结构

```text
living-brain/
├── brain/               # 纯神经内核（与外部世界完全解耦）
│   ├── config.py        # 模型尺寸、时间常数、视网膜模式配置
│   ├── retina.py        # 720p 动态分辨率生物 V1 视网膜（v1_prewired / raw）
│   ├── homeostasis.py   # k-WTA + 自适应阈值 + 神经疲劳 + Oja 范数约束
│   ├── cortex_bdh.py    # BDH 稀疏皮层 + O(1) Delta-Rule 赫布快权重
│   ├── hierarchy_pc.py  # z_H/z_L 双速预测编码 + MCPC 做梦动力学
│   ├── active_motor.py  # 内感受自由能 + 三因子低通阻尼原始肌肉
│   └── living_brain.py  # 统一 step(SensoryPacket) -> (MotorCommand, BrainTelemetry)
├── contracts/           # 标准化生物感官包、肌肉指令与只读脑电快照契约
├── bridge/              # MC 1.21.1 LivingBodyMod 动态分辨率二进制神经干编解码
└── benchmarks/          # WP-1 量化硬门禁验收脚本
```
