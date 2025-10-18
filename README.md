# MVP-1: Active Attention with AU/LoRA + L-GRH + RSFT

MVP-1 是一个基于 Transformer 的 PoC 项目，验证"主动注意力 Top-k 细化 + AU/LoRA + 同层高速路 L-GRH"架构的有效性。

## 📋 项目概述

- **基座模型**：`EleutherAI/pythia-160m`（162M 参数）
- **主干**：12 层 Transformer
- **核心模块**：
  - LoRA-AU（Abstraction Unit）：轻量抽象/调制层
  - L-GRH（Layer-Gated Residual Highway）：同层高速路
  - Active Attention：两相前向（coarse → refine）+ Top-k 细化
  - RSFT：验证器增强训练
- **任务**：
  - 任务 A：HTML → JSON 抽取（SWDE 数据集）
  - 任务 B：代码生成（MBPP 训练 + HumanEval 评测）

详见：
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) - 完整架构设计
- [`spec.md`](spec.md) - 技术规格书
- [`mvp-1.txt`](mvp-1.txt) - 简明总览

## 🚀 快速开始

### 1. 环境设置

**前提条件**：
- Anaconda/Miniconda
- CUDA 12.1（GTX 1660 6GB）
- Python 3.10

**一键设置**：
```bash
bash scripts/setup.sh
```

或手动：
```bash
# 创建 conda 环境
conda env create -f config.yaml

# 激活环境
conda activate ai_poc

# 下载数据
python scripts/download_data.py --data-dir ./data --datasets all
```

### 2. 运行测试

验证核心不变性（DoD 要求）：
```bash
python tests/test_invariants.py
```

测试包括：
- ✅ 初始不变性（B=0, γ=0）
- ✅ ρ=0/1 等价性
- ✅ 梯度可达性

### 3. 训练

**Step 1: Baseline**（纯 Transformer）
```bash
python scripts/train_baseline.py \
    --config configs/default.yaml \
    --task json_extraction \
    --output-dir outputs/step1_baseline
```

**Step 2: AU + L-GRH**（新！✨）
```bash
# 验证集成正确性
python scripts/verify_step2.py \
    --config configs/step2_au_lgrh.yaml

# 开始训练
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --verify-invariance \
    --output-dir outputs/step2_au_lgrh
```

详细指南：[`docs/STEP2_GUIDE.md`](docs/STEP2_GUIDE.md)

**一键复现**：
```bash
bash scripts/reproduce.sh
```

## 📁 项目结构

```
ai_poc/
├── config.yaml              # Conda 环境配置
├── configs/
│   ├── default.yaml             # 默认配置（Step 1）
│   └── step2_au_lgrh.yaml       # Step 2 配置（新！）
├── docs/
│   ├── ARCHITECTURE.md          # 架构设计文档
│   └── STEP2_GUIDE.md           # Step 2 使用指南（新！）
├── src/
│   ├── models/
│   │   ├── backbone.py      # Transformer 主干（Pythia 封装）
│   │   ├── lora_au.py       # LoRA-AU 模块
│   │   ├── lgrh.py          # L-GRH 同层高速路
│   │   └── active_attention.py  # 主动注意力（两相前向）
│   ├── tasks/
│   │   ├── json_extraction/ # JSON 抽取任务（SWDE）
│   │   │   ├── schemas.py   # JSON Schema 定义
│   │   │   ├── dataset.py   # 数据加载
│   │   │   └── verifier.py  # JSON Schema 验证器
│   │   └── code_problems/   # 代码生成任务（MBPP/HumanEval）
│   │       ├── dataset.py   # 数据加载
│   │       └── verifier.py  # pytest 沙箱验证器
│   ├── training/
│   │   ├── loop.py              # 训练循环 + RSFT
│   │   └── step2_monitor.py     # Step 2 监控工具（新！）
│   └── eval/
│       └── (待实现)
├── scripts/
│   ├── setup.sh                  # 环境设置脚本
│   ├── reproduce.sh              # 一键复现脚本
│   ├── download_data.py          # 数据下载脚本
│   ├── train_baseline.py         # Step 1 训练脚本
│   ├── train_with_au_lgrh.py     # Step 2 训练脚本（新！）
│   └── verify_step2.py           # Step 2 验证脚本（新！）
├── tests/
│   └── test_invariants.py   # 集成测试（DoD 不变性）
├── data/                    # 数据目录
├── outputs/                 # 输出/检查点
└── logs/                    # TensorBoard 日志
```

## 🎯 实施路线（3 步走）

### ✅ Step 1: Baseline
- [x] 纯 Transformer（无 AU/L-GRH/主动注意力）
- [x] 训练循环可运行
- [x] 产出第一条 baseline 指标

### ✅ Step 2: AU + L-GRH
- [x] 集成 LoRA-AU（两处插槽：层 3、6）
- [x] 集成 L-GRH（同层，γ=0 初始化）
- [x] 验证初始前向一致性
- [x] 验证梯度可训练性
- [x] Step 2 训练脚本和监控工具
- [x] 完整验证和使用指南

### ⏳ Step 3: Active Attention + RSFT
- [ ] 两相前向（coarse → refine）
- [ ] Top-k 细化逻辑（ρ=0.10 + 滞回 + 最小驻留）
- [ ] RSFT 采样与验证
- [ ] A/B 测试与 Pareto 曲线
- [ ] 输出 PoC v0 报告

## 📊 成功标准（DoD）

**功能性**：
- [x] 训练循环可运行，无 NaN/Inf
- [ ] 验证器正确过滤样本
- [ ] Top-k 细化逻辑正确触发

**性能指标**：
- [ ] 至少一个任务上开启细化的中位 uplift 显著（p<0.05）
- [ ] 存在优于 baseline 的 Pareto 点
- [ ] 推理 P95 延迟抖动 < 15%，训练无 NaN

**可复现性**：
- [x] `reproduce.sh` 一键运行
- [ ] 输出 `results.json` 包含所有指标
- [ ] 生成 Pareto 曲线图（PNG/PDF）

## 🔧 技术栈

- **框架**：PyTorch + HuggingFace Transformers + PEFT + Accelerate
- **优化**：bitsandbytes（8-bit AdamW）
- **验证器**：jsonschema / fastjsonschema + pytest + subprocess
- **配置**：YAML
- **日志**：TensorBoard
- **质量**：pytest + ruff + black + mypy

## 📈 配置说明

主要超参数（`configs/default.yaml`）：

```yaml
model:
  backbone: "EleutherAI/pythia-160m"
  seq_len: 512  # 6GB 显存友好
  lora:
    rank: 8
    alpha: 4  # 必须 > 0！
    layers: [2, 5]  # 第 3、6 层
  lgrh:
    gamma_init: 0.0  # 零侵入
    highway_type: "mlp"
    mlp_expansion: 1.5

training:
  batch_size: 1  # 6GB 显存限制
  gradient_accumulation_steps: 32
  effective_batch_size: 32
  lr: 3.0e-4
  mixed_precision: "fp16"
  gradient_checkpointing: true

active_attention:
  rho: 0.10  # Top-k 10%
  hysteresis_delta: 0.05
  min_dwell_steps: 8
```

## ⚠️ 重要约束

1. **零侵入初始化**：
   - LoRA：`B=0`（但 `α>0`，不可为 0！）
   - L-GRH：`γ=0`
   
2. **掩码形状**：
   - `M.shape == [B, T, 1]`，在隐藏/词表维广播
   
3. **Coarse 模式**：
   - MVP-1：跳过 AU/L-GRH 模块（共享权重）
   - 不做 kernel 级减头（GPT-NeoX QKV 融合复杂）

4. **显存优化**（6GB 显卡）：
   - FP16 混合精度
   - Gradient checkpointing
   - batch_size=1 + 梯度累积
   - seq_len=512（暂不用 1024）

## 📚 参考文档

- [`ARCHITECTURE.md`](docs/ARCHITECTURE.md)：完整架构设计（v1.0）
- [`spec.md`](spec.md)：数学定义与公式规范
- [`mvp-1.txt`](mvp-1.txt)：简明版总览

## 📝 许可

本项目仅供研究使用。

## 🤝 贡献

欢迎提 Issue 和 PR！

---

**版本**：v0.2.0 (Step 2 AU + L-GRH)  
**最后更新**：2025-10-16

