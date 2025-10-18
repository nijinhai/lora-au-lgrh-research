# Step 2 使用指南：AU + L-GRH 集成

**版本**: v1.0  
**状态**: ✅ Ready  
**前置条件**: Step 1 Baseline 完成

---

## 📋 概述

Step 2 在 Baseline 基础上添加：
- **LoRA-AU**：参数高效的抽象单元（零侵入初始化）
- **L-GRH**：同层高速路（γ=0 初始化）

**关键目标**：
1. ✅ 验证零侵入初始化（B=0, γ=0）
2. ✅ 确认初始前向与 Baseline 一致
3. ✅ 验证梯度可以正确回传
4. ✅ 训练后 γ 和 ΔW 非零（可学习性）

---

## 🚀 快速开始（3 分钟）

### 1. 验证集成正确性

运行自动化验证脚本：

```bash
python scripts/verify_step2.py \
    --config configs/step2_au_lgrh.yaml \
    --device cuda
```

**预期输出**：
```
✅ PASS: lora_zero_init
✅ PASS: lgrh_zero_init
✅ PASS: forward_invariance
✅ PASS: gradient_flow
✅ PASS: parameter_counts
✅ PASS: memory_usage

🎉 ALL TESTS PASSED! Ready for Step 2 training.
```

### 2. 开始训练

**快速测试**（10 步）：
```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --max-steps 10 \
    --verify-invariance
```

**完整训练**：
```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --output-dir outputs/step2_au_lgrh
```

---

## 📖 详细步骤

### Step 2.1: 环境检查

```bash
# 确保环境已激活
conda activate ai_poc

# 检查依赖
python -c "import torch; import peft; print('✅ 环境正常')"

# 检查 GPU 显存
nvidia-smi
```

### Step 2.2: 验证零侵入初始化

运行完整验证：

```bash
python scripts/verify_step2.py \
    --config configs/step2_au_lgrh.yaml \
    --device cuda
```

**测试项目**：

| 测试 | 检查内容 | 通过条件 |
|------|---------|---------|
| **lora_zero_init** | LoRA B 矩阵 | 所有 B=0 |
| **lgrh_zero_init** | L-GRH γ 参数 | 所有 γ=0 |
| **forward_invariance** | 初始前向 | diff < 1e-5 |
| **gradient_flow** | 梯度回传 | 非零梯度 |
| **parameter_counts** | 参数效率 | < 10% 可训练 |
| **memory_usage** | 显存占用 | < 5.5 GB |

### Step 2.3: 训练（带验证）

**选项 A：JSON 抽取任务**

```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --max-steps 1000 \
    --verify-invariance \
    --output-dir outputs/step2_json
```

**选项 B：代码生成任务**

```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task code_problems \
    --max-steps 1000 \
    --verify-invariance \
    --output-dir outputs/step2_code
```

**选项 C：只用 LoRA（跳过 L-GRH）**

```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --skip-lgrh \
    --output-dir outputs/step2_lora_only
```

### Step 2.4: 监控训练

训练过程中会自动记录：
- LoRA B 矩阵的范数变化 (`||B||`)
- L-GRH γ 参数的值变化
- 梯度统计
- 损失曲线

**查看实时日志**：

```bash
# TensorBoard
tensorboard --logdir ./logs

# 或查看训练输出
tail -f outputs/step2_*/training.log
```

**查看 Step 2 专属指标**：

训练结束后会生成 `step2_metrics.json`：

```bash
cat outputs/step2_*/step2_metrics.json
```

内容示例：
```json
{
  "steps": [0, 10, 20, 30, ...],
  "lora_B_norms": {
    "layer2.qkv": [0.0, 0.0012, 0.0034, ...],
    "layer5.qkv": [0.0, 0.0009, 0.0028, ...]
  },
  "gamma_values": {
    "layer_2": [0.0, 0.001, 0.003, ...],
    "layer_5": [0.0, 0.001, 0.002, ...]
  }
}
```

---

## 🔬 关键验证点

### 1. 初始不变性（训练前）

**目标**: 确保 B=0, γ=0 时输出与 Baseline 完全一致

**验证方法**:
```bash
python scripts/verify_step2.py --config configs/step2_au_lgrh.yaml
```

**检查点**:
- ✅ 所有 LoRA B 矩阵范数 = 0
- ✅ 所有 L-GRH γ 值 = 0
- ✅ Logits 差异 < 1e-5

**如果失败**:
1. 检查 `lora_config.init_lora_weights = True`
2. 检查 `lgrh.gamma_init = 0.0`
3. 查看错误日志定位问题模块

### 2. 可训练性（训练 10-20 步后）

**目标**: 确保参数能够从零初始化开始学习

**验证方法**:
```bash
# 训练 20 步
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --max-steps 20

# 检查输出中的统计信息
```

**检查点**:
- ✅ LoRA B 范数 > 0（通常 1e-3 到 1e-2）
- ✅ L-GRH γ 值 ≠ 0（通常 1e-3 到 1e-1）
- ✅ 梯度非零且合理（无 NaN/Inf）

**如果失败**:
1. **LoRA 不学习**:
   - 检查 `alpha > 0`（不能为 0！）
   - 检查学习率（可能太小）
   - 验证梯度是否回传到 LoRA 参数

2. **L-GRH 不学习**:
   - 检查 `gamma_lr`（可能需要独立学习率）
   - 验证 L-GRH 模块在前向路径中

### 3. 参数效率

**目标**: 仅训练 < 10% 的参数

**验证方法**:
```bash
python scripts/verify_step2.py --config configs/step2_au_lgrh.yaml
```

**检查输出**:
```
Model parameters:
  Total: 162,322,944
  Trainable (LoRA): 1,048,576
  Trainable (L-GRH): 1,576,960
  Trainable (Total): 2,625,536
  Trainable ratio: 1.62% ✅
```

**预期范围**:
- LoRA (rank=8): ~0.5-1.5%
- L-GRH (MLP 1.5x): ~0.5-1.0%
- 总计: ~1-3%

---

## 📊 输出文件

训练完成后，输出目录包含：

```
outputs/step2_au_lgrh/
├── checkpoint-1000/
│   ├── adapter_config.json       # LoRA 配置
│   ├── adapter_model.safetensors # LoRA 权重
│   └── lgrh_modules.pt           # L-GRH 权重
├── step2_metrics.json            # Step 2 监控数据
├── training.log                  # 训练日志
└── config.yaml                   # 使用的配置
```

---

## 🐛 常见问题

### Q1: 初始不变性测试失败

**症状**: `forward_invariance` 测试 diff > 1e-5

**可能原因**:
1. LoRA B 矩阵未正确零初始化
2. L-GRH γ 未设为 0
3. 模型加载不一致（不同随机种子）

**解决方案**:
```python
# 检查 LoRA B 初始化
for name, param in model.named_parameters():
    if "lora_B" in name:
        print(f"{name}: {torch.norm(param).item():.2e}")

# 检查 L-GRH γ
for name, module in lgrh_wrapper.lgrh_modules.items():
    print(f"{name}.gamma: {module.gamma.item():.2e}")
```

### Q2: LoRA 参数不学习（范数保持为 0）

**症状**: 训练 100+ 步后 `||B||` 仍为 0

**可能原因**:
1. **Alpha = 0**（最常见！）
2. 学习率过小
3. 梯度未回传到 LoRA 参数

**解决方案**:
```yaml
# 检查配置
model:
  lora:
    alpha: 4.0  # ⚠️ 必须 > 0！不要设为 0 或 1e-5
```

### Q3: 显存不足（OOM）

**症状**: `CUDA out of memory` 错误

**解决方案**:

**方案 1**: 降低序列长度
```yaml
model:
  seq_len: 256  # 从 512 降到 256
```

**方案 2**: 增加梯度累积
```yaml
training:
  batch_size: 1
  gradient_accumulation_steps: 64  # 从 32 增加到 64
```

**方案 3**: 关闭梯度检查点（如果它反而更慢）
```yaml
training:
  gradient_checkpointing: false
```

### Q4: L-GRH γ 爆炸（> 1.0）

**症状**: γ 值增长过快，超过合理范围

**解决方案**:

**方案 1**: 降低 γ 的学习率
```yaml
model:
  lgrh:
    gamma_lr: 1.0e-4  # 从 1e-3 降到 1e-4
```

**方案 2**: 添加梯度裁剪（已默认启用）
```yaml
training:
  max_grad_norm: 1.0  # 确保启用
```

---

## 📈 成功标准

Step 2 完成的标志：

### ✅ 功能性
- [x] 所有验证测试通过（6/6）
- [x] 训练可以正常运行，无 NaN/Inf
- [x] LoRA 和 L-GRH 参数正常更新

### ✅ 数值正确性
- [x] 初始前向与 Baseline 一致（diff < 1e-5）
- [x] 训练后 `||B|| > 0` 且 `|γ| > 0`
- [x] 梯度范数在合理范围（1e-4 到 1e1）

### ✅ 性能指标
- [x] 参数效率：< 10% 参数可训练
- [x] 显存占用：< 5.5 GB（1660 友好）
- [x] 训练速度：与 Baseline 相近（± 20%）

---

## 🎯 下一步

完成 Step 2 后，可以进入 **Step 3: Active Attention + RSFT**

准备工作：
1. 保存 Step 2 的最佳检查点
2. 记录 LoRA/L-GRH 的训练曲线
3. 对比 Step 2 与 Baseline 的指标变化

Step 3 文档：待创建 `docs/STEP3_GUIDE.md`

---

## 📚 参考资料

- [ARCHITECTURE.md](ARCHITECTURE.md) - 完整架构设计
- [spec.md](../spec.md) - 数学定义与公式
- [PROJECT_STATUS.md](../PROJECT_STATUS.md) - 项目进度跟踪

---

**版本**: v1.0  
**最后更新**: 2025-10-16  
**作者**: AI Assistant

