# Step 2 快速启动指南

**目标**: 3 分钟内验证 Step 2 集成

---

## ⚡ 3 步开始

### 1️⃣ 激活环境（10 秒）

```bash
conda activate ai_poc
```

### 2️⃣ 验证集成（1 分钟）

```bash
python scripts/verify_step2.py --config configs/step2_au_lgrh.yaml
```

**预期输出**:
```
✅ PASS: lora_zero_init
✅ PASS: lgrh_zero_init
✅ PASS: forward_invariance
✅ PASS: gradient_flow
✅ PASS: parameter_counts
✅ PASS: memory_usage

🎉 ALL TESTS PASSED!
```

### 3️⃣ 快速训练测试（2 分钟）

```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --max-steps 10 \
    --verify-invariance
```

---

## ✅ 成功标志

如果看到以下输出，说明 Step 2 集成成功：

```
✅ PASSED: Initial forward is identical (diff < 1e-05)

[Step 10] AU/L-GRH Stats:
  LoRA B norms:
    layer2.qkv: 1.2345e-03 ✅
    layer5.qkv: 9.8765e-04 ✅
  L-GRH γ values:
    layer_2: 0.001234 ✅
    layer_5: 0.000987 ✅
```

---

## 🎯 下一步

**完整训练** (1000 步):
```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --output-dir outputs/step2_au_lgrh
```

**详细文档**: [`docs/STEP2_GUIDE.md`](docs/STEP2_GUIDE.md)

---

## 🐛 遇到问题？

### 问题 1: 导入错误

```bash
# 确保在正确的环境
conda activate ai_poc

# 检查依赖
python -c "import torch, peft, transformers; print('✅ OK')"
```

### 问题 2: 显存不足

编辑 `configs/step2_au_lgrh.yaml`:
```yaml
model:
  seq_len: 256  # 降低序列长度
training:
  gradient_accumulation_steps: 64  # 增加累积步数
```

### 问题 3: 测试失败

查看详细错误：
```bash
python scripts/verify_step2.py --config configs/step2_au_lgrh.yaml 2>&1 | tee verify.log
```

---

**版本**: v0.2.0  
**日期**: 2025-10-16

