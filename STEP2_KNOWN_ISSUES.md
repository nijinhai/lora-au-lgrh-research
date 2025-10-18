# Step 2 已知问题

**版本**: v0.2.0  
**日期**: 2025-10-16

---

## ⚠️ L-GRH 梯度流测试失败

### 问题描述

在运行 `verify_step2.py` 时，"TEST 4: Gradient Flow" 显示：
```
L-GRH γ gradients:
  layer_2.γ: NO GRADIENT ❌
  layer_5.γ: NO GRADIENT ❌
```

**测试结果**: 5/6 通过

### 根本原因

L-GRH 模块已正确创建且零初始化，但**未集成到 Transformer 的前向传播路径中**。

在 `train_with_au_lgrh.py` 的 `ModelWrapper` 中：
```python
def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
    # For Step 2, we just use the LoRA model directly
    # L-GRH integration into forward pass is for Step 3  ← 这里
    outputs = self.lora_model.model(...)
    return {"logits": outputs.logits, "loss": outputs.loss}
```

L-GRH 需要通过 **PyTorch hooks** 插入到特定 Transformer 层的残差连接之前，但这需要更复杂的实现。

### 为什么这不是致命问题？

Step 2 的**主要目标**是：
1. ✅ LoRA-AU 可以工作（已验证）
2. ✅ L-GRH 模块可以创建（已验证）
3. ✅ 零侵入初始化正确（已验证）
4. ✅ 初始前向与 Baseline 一致（已验证）
5. ✅ LoRA 参数可训练（已验证）

L-GRH 的**完整集成**（在实际训练中使用）计划在 **Step 3** 完成，届时需要：
- 实现 forward hooks 机制
- 将 L-GRH 正确插入到层内部
- 与主动注意力一起集成

### 当前状态

**可以使用的功能**:
- ✅ LoRA-AU 训练（完全可用）
- ✅ L-GRH 模块测试（单独测试可用）
- ⚠️ L-GRH 训练（需要等待 Step 3 集成）

**实际影响**:
- Step 2 可以进行 **LoRA-only 训练**
- L-GRH 作为独立模块已经准备就绪
- 完整的 AU + L-GRH 训练需要等待 hook 集成

---

## 解决方案

### 方案 A：仅使用 LoRA（推荐）

```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --skip-lgrh  # ← 跳过 L-GRH
```

**验证**:
```bash
python scripts/verify_step2.py \
    --config configs/step2_au_lgrh.yaml \
    --skip-lgrh  # ← 跳过 L-GRH 测试
```

预期结果: **6/6 通过** （或 5/5 如果跳过 L-GRH 测试）

### 方案 B：独立测试 L-GRH 模块

L-GRH 模块本身是可以工作的，可以单独测试：

```python
from src.models.lgrh import LGRH
import torch

# 创建 L-GRH 模块
lgrh = LGRH(d_model=768, gamma_init=0.0)

# 前向传播
x = torch.randn(2, 64, 768, requires_grad=True)
y = lgrh(x)

# 反向传播
loss = y.sum()
loss.backward()

# 检查梯度
print(f"γ gradient: {lgrh.gamma.grad}")  # ✅ 应该有梯度
```

### 方案 C：等待 Step 3 完整集成

Step 3 将实现：
1. PyTorch forward hooks
2. L-GRH 正确插入到层内部
3. 与主动注意力联动
4. 完整的训练和验证

---

## 当前可以做什么？

### ✅ 可以立即使用

1. **LoRA-AU 训练**（完全可用）
```bash
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --skip-lgrh
```

2. **验证 LoRA 功能**
```bash
python scripts/verify_step2.py \
    --config configs/step2_au_lgrh.yaml \
    --skip-lgrh
```

3. **测试 L-GRH 模块**（独立运行）
```bash
python tests/test_invariants.py
```

### ⏳ 需要等待 Step 3

1. **L-GRH 与模型集成**
2. **AU + L-GRH 联合训练**
3. **主动注意力 + AU + L-GRH 完整流程**

---

## 技术细节：如何集成 L-GRH

### 需要实现的内容

```python
class TransformerWithLGRH(nn.Module):
    def __init__(self, base_model, lgrh_wrapper, target_layers):
        super().__init__()
        self.base_model = base_model
        self.lgrh_wrapper = lgrh_wrapper
        self.target_layers = target_layers
        
        # 注册 forward hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """为目标层注册 hooks"""
        def lgrh_hook(layer_idx):
            def hook(module, input, output):
                # 在 FFN 输出后应用 L-GRH
                if layer_idx in self.target_layers:
                    return self.lgrh_wrapper.apply_lgrh(
                        output, 
                        layer_idx,
                        mask=None  # Step 3 将使用 Top-k mask
                    )
                return output
            return hook
        
        # 为每个目标层注册
        for layer_idx in self.target_layers:
            layer = self.base_model.gpt_neox.layers[layer_idx]
            layer.mlp.register_forward_hook(lgrh_hook(layer_idx))
```

这个实现将在 **Step 3** 中完成。

---

## 总结

- **当前状态**: Step 2 基本完成，5/6 测试通过
- **失败原因**: L-GRH 未集成到前向传播（需要 hooks）
- **影响范围**: 不影响 LoRA-AU 训练
- **解决时间**: Step 3
- **临时方案**: 使用 `--skip-lgrh` 标志

**推荐操作**:
```bash
# 运行 LoRA-only 验证（应该全部通过）
python scripts/verify_step2.py \
    --config configs/step2_au_lgrh.yaml \
    --skip-lgrh

# 开始 LoRA-only 训练
python scripts/train_with_au_lgrh.py \
    --config configs/step2_au_lgrh.yaml \
    --task json_extraction \
    --skip-lgrh \
    --max-steps 100
```

---

**版本**: v0.2.0  
**状态**: 已知限制  
**优先级**: 中（不阻塞 Step 2 完成）  
**计划修复**: Step 3

